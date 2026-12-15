
from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from .database import SessionLocal
from .features import EDUCATION_MAP, FEATURES, MARITAL_STATUS_MAP
from .models_db import Customer as CustomerDB, Prediction
from .schemas import (
    BatchIn,
    CampaignCustomer,
    ClassificationOut,
    ClusterOut,
    Customer,
    SpendingOut,
)


# Modellverzeichnis festlegen
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


# FastAPI-Anwendung initialisieren
app = FastAPI(
    title="Marktkampagne – Kundenanalyse mit Machine Learning",
    version="1.0.0",
    description=(
        "Prognose der Kampagnen-Annahme, "
        "Kundensegment (Cluster) und Gesamtausgaben."
    ),
)


# Modell-Cache initialisieren
_cache = {}


# Datenbanksitzung erstellen und verwalten
def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()


# Vorhersage in der Datenbank speichern
def save_prediction(
    db: Session,
    model_type: str,
    result: dict,
    customer_id: int | None = None,
):
    prediction = Prediction(
        customer_id=customer_id,
        model_type=model_type,
        result=result,
    )

    try:
        db.add(prediction)
        db.commit()
        db.refresh(prediction)

        return prediction

    except Exception:
        db.rollback()
        raise


# Machine-Learning-Modell laden
def model(name: str):
    if name not in _cache:
        path = MODELS_DIR / f"{name}_model.joblib"

        if not path.exists():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Modell '{path.name}' nicht gefunden. "
                    "Bitte zuerst python train.py ausführen."
                ),
            )

        _cache[name] = joblib.load(path)

    return _cache[name]


# Kundendaten in einen DataFrame umwandeln
def frame(customers: list[Customer]) -> pd.DataFrame:
    data = [customer.model_dump() for customer in customers]
    df = pd.DataFrame(data)

    # Englische Kategorien in deutsche Kategorien umwandeln
    df["education"] = df["education"].map(EDUCATION_MAP)
    df["marital_status"] = df["marital_status"].map(MARITAL_STATUS_MAP)

    return df[FEATURES]

# Kundendaten einschließlich früherer Kampagnen in einen DataFrame umwandeln
def campaign_frame(customers: list[CampaignCustomer]) -> pd.DataFrame:
    data = [customer.model_dump() for customer in customers]
    df = pd.DataFrame(data)

    # Englische Kategorien in deutsche Kategorien umwandeln
    df["education"] = df["education"].map(EDUCATION_MAP)
    df["marital_status"] = df["marital_status"].map(MARITAL_STATUS_MAP)

    campaign_features = [
        "Kampagne_1_Akzeptiert",
        "Kampagne_2_Akzeptiert",
        "Kampagne_3_Akzeptiert",
        "Kampagne_4_Akzeptiert",
        "Kampagne_5_Akzeptiert",
    ]

    return df[FEATURES[:10] + campaign_features + FEATURES[10:]]

# Kampagnenannahme vorhersagen
def classify(df: pd.DataFrame):
    m = model("classification")
    probabilities = m.predict_proba(df)[:, 1]

    return [
        ClassificationOut(
            accepts_campaign=bool(p >= 0.5),
            probability=round(float(p), 4),
            model=type(m[-1]).__name__,
        )
        for p in probabilities
    ]


# Kundensegment vorhersagen
def cluster(df: pd.DataFrame):
    artifacts = model("clustering")

    preprocessor = artifacts["preprocessor"]
    kmeans = artifacts["model"]

    X_transformed = preprocessor.transform(df)
    predictions = kmeans.predict(X_transformed)

    return [
        ClusterOut(
            cluster=int(c),
            label=f"Cluster {int(c)}",
        )
        for c in predictions
    ]


# Gesamtausgaben vorhersagen
def spend(df: pd.DataFrame):
    m = model("regression")
    predictions = m.predict(df)

    return [
        SpendingOut(
            predicted_total_spending=round(float(v), 2),
            model=type(m[-1]).__name__,
        )
        for v in predictions
    ]


# API-Status und Modellverfügbarkeit überprüfen

@app.get("/health", tags=["system"])
def health():
    names = ("classification", "clustering", "regression")
    model_status = {}

    for name in names:
        try:
            model(name)
            model_status[name] = True
        except Exception:
            model_status[name] = False

    all_available = all(model_status.values())

    return {
        "status": "ok" if all_available else "degraded",
        "models": model_status,
    }


# Modellkennzahlen abrufen
@app.get("/metrics", tags=["system"])
def metrics():
    path = MODELS_DIR / "metrics.json"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="metrics.json nicht gefunden.",
        )

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="metrics.json enthält ungültiges JSON.",
        )

# Kampagnenannahme vorhersagen und Ergebnis speichern
@app.post(
    "/predict/campaign",
    response_model=ClassificationOut,
    tags=["prediction"],
)
def predict_campaign(
    c: CampaignCustomer,
    db: Session = Depends(get_db),
):
    result = classify(campaign_frame([c]))[0]

    save_prediction(
        db=db,
        model_type="campaign",
        result=result.model_dump(),
        customer_id=c.customer_id,
    )

    return result


# Kundensegment vorhersagen und Ergebnis speichern
@app.post(
    "/predict/cluster",
    response_model=ClusterOut,
    tags=["prediction"],
)
def predict_cluster(
    c: Customer,
    db: Session = Depends(get_db),
):
    result = cluster(frame([c]))[0]

    save_prediction(
        db=db,
        model_type="cluster",
        result=result.model_dump(),
        customer_id=c.customer_id,
    )

    return result


# Gesamtausgaben vorhersagen und Ergebnis speichern
@app.post(
    "/predict/spending",
    response_model=SpendingOut,
    tags=["prediction"],
)
def predict_spending(
    c: Customer,
    db: Session = Depends(get_db),
):
    result = spend(frame([c]))[0]

    save_prediction(
        db=db,
        model_type="spending",
        result=result.model_dump(),
        customer_id=c.customer_id,
    )

    return result


# Alle drei Vorhersagen ausführen und Ergebnisse speichern

# Alle drei Vorhersagen ausführen und gemeinsam speichern
@app.post("/predict/all", tags=["prediction"])
def predict_all(
    c: CampaignCustomer,
    db: Session = Depends(get_db),
):
    df = frame([c])
    df_campaign = campaign_frame([c])

    campaign_result = classify(df_campaign)[0]
    cluster_result = cluster(df)[0]
    spending_result = spend(df)[0]

    predictions = [
        {
            "customer_id": c.customer_id,
            "model_type": "campaign",
            "result": campaign_result.model_dump(),
        },
        {
            "customer_id": c.customer_id,
            "model_type": "cluster",
            "result": cluster_result.model_dump(),
        },
        {
            "customer_id": c.customer_id,
            "model_type": "spending",
            "result": spending_result.model_dump(),
        },
    ]

    save_predictions(db=db, predictions=predictions)

    return {
        "campaign": campaign_result,
        "cluster": cluster_result,
        "spending": spending_result,
    }


# Mehrere Vorhersagen in einer gemeinsamen Transaktion speichern
def save_predictions(db: Session, predictions: list[dict]):
    entries = [
        Prediction(
            customer_id=item["customer_id"],
            model_type=item["model_type"],
            result=item["result"],
        )
        for item in predictions
    ]

    try:
        db.add_all(entries)
        db.commit()
        return entries

    except Exception:
        db.rollback()
        raise


# Vorhersagen für mehrere Kunden ausführen und Ergebnisse speichern
@app.post("/predict/batch", tags=["prediction"])
def predict_batch(
    b: BatchIn,
    db: Session = Depends(get_db),
):

    # Prüfen, ob alle angegebenen Kunden in der Datenbank existieren
    customer_ids = {
        customer.customer_id
        for customer in b.customers
        if customer.customer_id is not None
    }

    if customer_ids:
        existing_ids = {
            row[0]
            for row in db.query(CustomerDB.customer_id)
            .filter(CustomerDB.customer_id.in_(customer_ids))
            .all()
        }

        missing_ids = sorted(customer_ids - existing_ids)

        if missing_ids:
            raise HTTPException(
                status_code=404,
                detail=f"Customer(s) not found: {missing_ids}",
            )
    
    df = frame(b.customers)
    df_campaign = campaign_frame(b.customers)

    campaign_results = classify(df_campaign)
    cluster_results = cluster(df)
    spending_results = spend(df)
     # Alle Vorhersagen sammeln und gemeinsam speichern
    predictions = []

    for customer, result in zip(b.customers, campaign_results):
        predictions.append({
            "customer_id": customer.customer_id,
            "model_type": "campaign",
            "result": result.model_dump(),
        })

    for customer, result in zip(b.customers, cluster_results):
        predictions.append({
            "customer_id": customer.customer_id,
            "model_type": "cluster",
            "result": result.model_dump(),
        })

    for customer, result in zip(b.customers, spending_results):
        predictions.append({
            "customer_id": customer.customer_id,
            "model_type": "spending",
            "result": result.model_dump(),
        })

    save_predictions(db=db, predictions=predictions)

    return {
        "campaign": campaign_results,
        "cluster": cluster_results,
        "spending": spending_results,
    }


# Gespeicherte Vorhersagen aus der Datenbank abrufen
@app.get("/predictions", tags=["history"])
def get_predictions(
    customer_id: int | None = Query(
        default=None,
        ge=1,
        description="Optionale Kunden-ID zur Filterung der Vorhersagen",
    ),
    limit: int = Query(
        default=100,
        ge=1,
        le=500,
        description="Maximale Anzahl der zurückgegebenen Vorhersagen",
    ),
    db: Session = Depends(get_db),
):
    query = db.query(Prediction)

    # Nach Kunden-ID filtern, falls angegeben
    if customer_id is not None:
        query = query.filter(Prediction.customer_id == customer_id)

    # Vorhersagen nach Datum und ID absteigend sortieren
    predictions = (
        query
        .order_by(
            Prediction.created_at.desc(),
            Prediction.id.desc(),
        )
        .limit(limit)
        .all()
    )

    return [
        {
            "id": prediction.id,
            "customer_id": prediction.customer_id,
            "model_type": prediction.model_type,
            "result": prediction.result,
            "created_at": prediction.created_at,
        }
        for prediction in predictions
    ]


# Nur die neuesten Vorhersagen pro Kunde und Modell abrufen
@app.get("/predictions/latest", tags=["history"])
def get_latest_predictions(
    customer_id: int | None = Query(
        default=None,
        ge=1,
        description="Optionale Kunden-ID zur Filterung",
    ),
    db: Session = Depends(get_db),
):
    latest_ids = (
        db.query(
            func.max(Prediction.id).label("latest_id")
        )
        .filter(Prediction.customer_id.isnot(None))
    )

    if customer_id is not None:
        latest_ids = latest_ids.filter(
            Prediction.customer_id == customer_id
        )

    latest_ids = (
        latest_ids
        .group_by(
            Prediction.customer_id,
            Prediction.model_type,
        )
        .subquery()
    )

    predictions = (
        db.query(Prediction)
        .join(
            latest_ids,
            Prediction.id == latest_ids.c.latest_id,
        )
        .order_by(
            Prediction.customer_id.asc(),
            Prediction.model_type.asc(),
        )
        .all()
    )

    return [
        {
            "id": prediction.id,
            "customer_id": prediction.customer_id,
            "model_type": prediction.model_type,
            "result": prediction.result,
            "created_at": prediction.created_at,
        }
        for prediction in predictions
    ]

# Einzelne Vorhersage anhand ihrer ID abrufen
@app.get("/predictions/{prediction_id}", tags=["history"])
def get_prediction_by_id(
    prediction_id: int,
    db: Session = Depends(get_db),
):
    # Vorhersage anhand der ID suchen
    prediction = (
        db.query(Prediction)
        .filter(Prediction.id == prediction_id)
        .first()
    )


    # Fehlermeldung, wenn keine Vorhersage gefunden wurde
    if prediction is None:
        raise HTTPException(
            status_code=404,
            detail="Vorhersage nicht gefunden",
        )

    # Gefundene Vorhersage zurückgeben
    return {
        "id": prediction.id,
        "customer_id": prediction.customer_id,
        "model_type": prediction.model_type,
        "result": prediction.result,
        "created_at": prediction.created_at,
    }


# Zusätzliche statistische Analysen des Clusterings abrufen
@app.get("/cluster/stats", tags=["clustering"])
def cluster_stats():
    path = MODELS_DIR / "cluster_stats.json"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="cluster_stats.json nicht gefunden.",
        )

    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="cluster_stats.json enthält ungültiges JSON.",
        )


# Wichtigkeit der Variablen für die Kampagnenvorhersage abrufen
@app.get("/feature-importance", tags=["system"])
def feature_importance():
    pipeline = model("classification")

    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["model"]

        feature_names = preprocessor.get_feature_names_out()
        importances = classifier.feature_importances_

        if len(feature_names) != len(importances):
            raise HTTPException(
                status_code=500,
                detail="Anzahl der Variablen und Importances stimmt nicht überein.",
            )

        results = {}

        for feature_name, importance in zip(feature_names, importances):
            original_name = feature_name.split("__", 1)[-1]

            if original_name.startswith("education_"):
                original_name = "education"
            elif original_name.startswith("marital_status_"):
                original_name = "marital_status"

            results[original_name] = (
                results.get(original_name, 0.0) + float(importance)
            )

        sorted_results = sorted(
            results.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return {
            "model": "RandomForestClassifier",
            "method": "MDI (Mean Decrease in Impurity)",
            "n_features": len(sorted_results),
            "features": [
                {
                    "feature": feature,
                    "importance": importance,
                    "importance_percent": round(importance * 100, 2),
                }
                for feature, importance in sorted_results
            ],
        }

    except (AttributeError, KeyError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Feature Importance konnte nicht berechnet werden: {exc}",
        )

# Kumulative Gains- und Lift-Analyse abrufen
@app.get("/gains", tags=["evaluation"])
def gains():
    path = MODELS_DIR / "gains.json"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="gains.json nicht gefunden.",
        )

    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="gains.json enthält ungültiges JSON.",
        )
