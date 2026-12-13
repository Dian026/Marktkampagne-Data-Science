
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    silhouette_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from app.features import (
    FEATURES,
    NUMERIC,
    CATEGORICAL,
    CAMPAIGN_FEATURES,
    CLASSIFICATION_FEATURES,
    CLASSIFICATION_NUMERIC,
    CSV_MAP,
    SPEND_COLS,
    TARGET_CLASSIFICATION,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Marktkampagne.csv"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

METRICS = {}

# Variablen für die Ausgabenprognose bei der Registrierung
REGRESSION_FEATURES = [
    "age",
    "income",
    "kidhome",
    "teenhome",
    "education",
    "marital_status",
]

REGRESSION_NUMERIC = [
    "age",
    "income",
    "kidhome",
    "teenhome",
]

REGRESSION_CATEGORICAL = [
    "education",
    "marital_status",
]


def save_metrics():
    """Speichert die Modellmetriken in metrics.json."""

    metrics_path = MODEL_DIR / "metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(METRICS, file, indent=4, ensure_ascii=False)

    print(f"\nMetriken gespeichert unter: {metrics_path}")




def load_data():
    """Lädt und bereitet den deutschen Kundendatensatz vor."""

    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    required = [
        "Geburtsjahr",
        "Datum_Kunde",
        TARGET_CLASSIFICATION,
        *CAMPAIGN_FEATURES,
        *SPEND_COLS,
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Fehlende CSV-Spalten: {missing}")

    # Geburtsjahr und Anmeldedatum numerisch bzw. als Datum einlesen
    df["Geburtsjahr"] = pd.to_numeric(
        df["Geburtsjahr"], errors="coerce"
    )

    df["Datum_Kunde"] = pd.to_datetime(
        df["Datum_Kunde"],
        format="%d-%m-%Y",
        errors="coerce"
    )

      
    # Alter zum Zeitpunkt der Kundenregistrierung berechnen
    df["age"] = (
        df["Datum_Kunde"].dt.year - df["Geburtsjahr"]
    )

    # Unplausible Alterswerte als fehlende Werte behandeln
    df.loc[~df["age"].between(16, 110), "age"] = float("nan")

    # Einkommen als numerischen Wert einlesen
    df["Einkommen"] = pd.to_numeric(
        df["Einkommen"], errors="coerce"
    )

    # Unplausiblen Einkommenswert als fehlenden Wert behandeln
    df.loc[df["Einkommen"] == 666666, "Einkommen"] = float("nan")


    # Gesamtausgaben aus den sechs Produktkategorien berechnen
    df["total_spending"] = df[SPEND_COLS].apply(
        pd.to_numeric, errors="coerce"
    ).sum(axis=1)


    # Frühere Kampagnen als binäre Variablen überprüfen
    for col in CAMPAIGN_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

        if df[col].isna().any() or not df[col].isin([0, 1]).all():
            raise ValueError(
                f"Ungültige Werte in der Kampagnenspalte: {col}"
            )
    # Deutsche Spaltennamen in interne englische Namen umwandeln
    df = df.rename(columns=CSV_MAP)

    # Zielvariablen vorbereiten
    y_class = pd.to_numeric(
        df[TARGET_CLASSIFICATION], errors="coerce"
    )

    y_reg = df["total_spending"]

    # Überprüfen, ob alle Klassifikationsvariablen vorhanden sind
    missing_features = [
        col for col in CLASSIFICATION_FEATURES if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Fehlende Klassifikationsvariablen: {missing_features}"
        )

    # Überprüfen, ob alle Regressionsvariablen vorhanden sind
    missing_regression_features = [
        col for col in REGRESSION_FEATURES if col not in df.columns
    ]

    if missing_regression_features:
        raise ValueError(
            f"Fehlende Regressionsvariablen: {missing_regression_features}"
        )
    print("Datensatz erfolgreich geladen.")
    print("Anzahl der Kunden:", len(df))
    print("Anzahl der Klassifikationsvariablen:", len(CLASSIFICATION_FEATURES))
    print("Anzahl der Regressionsvariablen:", len(REGRESSION_FEATURES))

    return df, y_class, y_reg


def make_preprocessor(
    numeric_features=None,
    categorical_features=None,
):
    """Erstellt einen passenden Vorverarbeitungsprozess."""

    if numeric_features is None:
        numeric_features = NUMERIC

    if categorical_features is None:
        categorical_features = CATEGORICAL

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


def create_groups(X):
    """Erkennt identische Kundenprofile anhand der Modellvariablen."""

    profiles = pd.MultiIndex.from_frame(X)

    groups, _ = pd.factorize(profiles, sort=False)

    return groups


def group_train_test_split(X, y):
    """Trennt Trainings- und Testdaten ohne gemeinsame Kundenprofile."""

    groups = create_groups(X)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])

    shared_groups = train_groups.intersection(test_groups)

    if shared_groups:
        raise RuntimeError(
            "Identische Kundenprofile befinden sich gleichzeitig "
            "in Trainings- und Testdaten."
        )

    print("Trainingsdaten:", len(X_train))
    print("Testdaten:", len(X_test))
    print("Trainingsgruppen:", len(train_groups))
    print("Testgruppen:", len(test_groups))
    print("Gemeinsame Profilgruppen:", len(shared_groups))

    return X_train, X_test, y_train, y_test


def train_classification(df, y):
    """Trainiert das Modell zur Vorhersage der Kampagnenannahme."""

    # Nur Datensätze mit bekanntem Zielwert verwenden
    valid = y.notna()

    X = df.loc[valid, CLASSIFICATION_FEATURES]
    y = y.loc[valid].astype(int)

    # Identische Kundenprofile nicht auf beide Datensätze verteilen
    X_train, X_test, y_train, y_test = group_train_test_split(
        X, y
    )

    model = Pipeline([
        (
            "preprocessor",
            make_preprocessor(
                numeric_features=CLASSIFICATION_NUMERIC,
                categorical_features=CATEGORICAL,
            ),
        ),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, probabilities)

    print("\nKLASSIFIKATION")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    METRICS["classification"] = {
        "model": "RandomForestClassifier",
        "evaluation": "group_based_test",
        "split_method": "GroupShuffleSplit",
        "test_size": 0.20,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": CLASSIFICATION_FEATURES,
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
    }

    joblib.dump(
        model,
        MODEL_DIR / "classification_model.joblib"
    )

    print("Klassifikationsmodell gespeichert.")


def train_clustering(df):
    """Trainiert das K-Means-Modell zur Kundensegmentierung."""

    # Alle zwölf Modellvariablen für die Segmentierung verwenden
    X = df[FEATURES].copy()

    preprocessor = make_preprocessor()
    X_transformed = preprocessor.fit_transform(X)

    model = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10,
    )

    clusters = model.fit_predict(X_transformed)

    cluster_distribution = (
        pd.Series(clusters)
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # Interne Qualität der Segmentierung bewerten
    silhouette = silhouette_score(
        X_transformed,
        clusters
    )

    print("\nCLUSTERING")
    print("Anzahl der Kunden:", len(clusters))
    print("Clusterverteilung:", cluster_distribution)
    print("Silhouette Score:", round(silhouette, 4))

    METRICS["clustering"] = {
        "model": "KMeans",
        "evaluation": "training_data",
        "n_clusters": 2,
        "n_customers": int(len(clusters)),
        "features": FEATURES,
        "cluster_distribution": {
            str(key): int(value)
            for key, value in cluster_distribution.items()
        },
        "silhouette_score": round(float(silhouette), 4),
    }

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "model": model,
        },
        MODEL_DIR / "clustering_model.joblib",
    )

    print("Clustering-Modell gespeichert.")


def train_regression(df, y):
    """Trainiert das Modell zur Vorhersage der Kundenausgaben."""

    # Nur Kunden mit gültigem Zielwert verwenden
    valid = y.notna()

    # Nur beim Registrierungszeitpunkt verfügbare Variablen verwenden
    X = df.loc[valid, REGRESSION_FEATURES].copy()
    y = y.loc[valid]

    # Identische Kundenprofile nicht auf beide Datensätze verteilen
    X_train, X_test, y_train, y_test = group_train_test_split(
        X, y
    )

    regression_preprocessor = make_preprocessor(
        numeric_features=REGRESSION_NUMERIC,
        categorical_features=REGRESSION_CATEGORICAL,
    )

    model = Pipeline([
        ("preprocessor", regression_preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(
        y_test, predictions
    ) ** 0.5

    print("\nREGRESSION")
    print("R²:", round(r2, 4))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))

    METRICS["regression"] = {
        "model": "RandomForestRegressor",
        "evaluation": "group_based_test",
        "split_method": "GroupShuffleSplit",
        "test_size": 0.20,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": REGRESSION_FEATURES,
        "r2_score": round(float(r2), 4),
        "mae": round(float(mae), 2),
        "rmse": round(float(rmse), 2),
    }

    joblib.dump(
        model,
        MODEL_DIR / "regression_model.joblib"
    )

    print("Regressionsmodell gespeichert.")


def main():
    """Führt das Training aller drei Machine-Learning-Modelle aus."""

    print("Lade den Datensatz Marktkampagne...")

    df, y_class, y_reg = load_data()

    print("Datensatzdimensionen:", df.shape)

    train_classification(df, y_class)
    train_clustering(df)
    train_regression(df, y_reg)

    # Modellmetriken speichern
    save_metrics()

    print("\nAlle Modelltrainings wurden abgeschlossen.")
    print("Gespeicherte Modelle:", MODEL_DIR)


if __name__ == "__main__":
    main()

