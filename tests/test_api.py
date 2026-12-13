
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import main
from app.main import app, frame, save_prediction, save_predictions
from app.models_db import Customer, Prediction
from app.schemas import Customer as CustomerSchema


# Projektverzeichnis festlegen
ROOT = Path(__file__).resolve().parent.parent


# Erforderliche Modell-Dateien überprüfen
REQUIRED_MODELS = [
    "classification_model.joblib",
    "clustering_model.joblib",
    "regression_model.joblib",
    "metrics.json",
]


def test_required_model_files_exist():
    missing_models = [
        name
        for name in REQUIRED_MODELS
        if not (ROOT / "models" / name).is_file()
    ]

    assert not missing_models, (
        f"Fehlende Modell-Dateien: {missing_models}. "
        "Bitte zuerst python train.py ausführen."
    )


def test_frame_translates_english_categories():
    customer = CustomerSchema(**CUST)
    df = frame([customer])

    assert df.loc[0, "education"] == "Hochschulabschluss"
    assert df.loc[0, "marital_status"] == "Verheiratet"

# Test-Client initialisieren
c = TestClient(app)


# Beispieldaten für API-Tests
CUST = {
    "age": 45,
    "education": "Graduation",
    "marital_status": "Married",
    "income": 52000,
    "kidhome": 1,
    "teenhome": 0,
    "recency": 20,
    "num_deals": 2,
    "num_web": 4,
    "num_catalog": 3,
    "num_store": 6,
    "web_visits_month": 5,
    "Kampagne_1_Akzeptiert": 0,
    "Kampagne_2_Akzeptiert": 0,
    "Kampagne_3_Akzeptiert": 0,
    "Kampagne_4_Akzeptiert": 0,
    "Kampagne_5_Akzeptiert": 0,
}

def test_health():
    assert c.get("/health").json()["status"] == "ok"


def test_health_model_unavailable(monkeypatch, tmp_path):
    # Simuler un répertoire sans fichiers modèles
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path)

    # Utiliser un cache vide pour forcer le chargement des modèles
    monkeypatch.setattr(main, "_cache", {})

    response = c.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "degraded"
    assert result["models"] == {
        "classification": False,
        "clustering": False,
        "regression": False,
    }


def test_campaign():
    response = c.post("/predict/campaign", json=CUST)

    assert response.status_code == 200
    assert 0 <= response.json()["probability"] <= 1


def test_cluster():
    response = c.post("/predict/cluster", json=CUST)

    assert response.status_code == 200
    assert response.json()["cluster"] in (0, 1)


def test_spending():
    response = c.post("/predict/spending", json=CUST)

    assert response.status_code == 200
    assert response.json()["predicted_total_spending"] > 0


def test_batch():
    response = c.post(
        "/predict/batch",
        json={"customers": [CUST, CUST]},
    )

    assert response.status_code == 200
    assert len(response.json()["campaign"]) == 2

def test_validation():
    # Alter unterhalb des erlaubten Bereichs
    response = c.post(
        "/predict/all",
        json={**CUST, "age": 5},
    )
    assert response.status_code == 422

    # Alter oberhalb des erlaubten Bereichs
    response = c.post(
        "/predict/all",
        json={**CUST, "age": 120},
    )
    assert response.status_code == 422

    # Negatives Einkommen
    response = c.post(
        "/predict/all",
        json={**CUST, "income": -1000},
    )
    assert response.status_code == 422

    # Ungültiger Datentyp
    response = c.post(
        "/predict/all",
        json={**CUST, "age": "ungültig"},
    )
    assert response.status_code == 422

    # Fehlende Pflichtfelder
    response = c.post(
        "/predict/all",
        json={"age": 30},
    )
    assert response.status_code == 422

    # Ungültige Bildungskategorie
    response = c.post(
        "/predict/all",
        json={**CUST, "education": "Unknown"},
    )
    assert response.status_code == 422

    # Ungültiger Familienstand
    response = c.post(
        "/predict/all",
        json={**CUST, "marital_status": "Unknown"},
    )
    assert response.status_code == 422
# Hilfsfunktion: Testkunden und Testvorhersagen erstellen
def create_history_data(db_session):
    customer1 = Customer(
        customer_id=900001,
        income=52000,
        birth_year=1981,
        education="Graduation",
        marital_status="Married",
    )

    customer2 = Customer(
        customer_id=900002,
        income=65000,
        birth_year=1975,
        education="Master",
        marital_status="Single",
    )

    db_session.add_all([customer1, customer2])
    db_session.flush()

    predictions = [
        Prediction(
            customer_id=900001,
            model_type="campaign",
            result={"probability": 0.75},
        ),
        Prediction(
            customer_id=900001,
            model_type="spending",
            result={"predicted_total_spending": 450.50},
        ),
        Prediction(
            customer_id=900002,
            model_type="cluster",
            result={"cluster": 1},
        ),
    ]

    db_session.add_all(predictions)
    db_session.commit()

    return predictions


# Alle gespeicherten Vorhersagen abrufen
def test_get_predictions(db_session):
    create_history_data(db_session)

    response = c.get("/predictions")

    assert response.status_code == 200
    assert len(response.json()) == 3


# Vorhersagen nach Kunden-ID filtern
def test_get_predictions_by_customer(db_session):
    create_history_data(db_session)

    response = c.get("/predictions?customer_id=900001")

    assert response.status_code == 200
    assert len(response.json()) == 2
    assert all(
        item["customer_id"] == 900001
        for item in response.json()
    )


# Maximale Anzahl der Ergebnisse überprüfen
def test_get_predictions_limit(db_session):
    create_history_data(db_session)

    response = c.get("/predictions?limit=2")

    assert response.status_code == 200
    assert len(response.json()) == 2


# Einzelne Vorhersage anhand ihrer ID abrufen
def test_get_prediction_by_id(db_session):
    predictions = create_history_data(db_session)
    prediction_id = predictions[0].id

    response = c.get(f"/predictions/{prediction_id}")

    assert response.status_code == 200
    assert response.json()["id"] == prediction_id
    assert response.json()["model_type"] == "campaign"


# Nicht vorhandene Vorhersage überprüfen
def test_get_prediction_not_found():
    response = c.get("/predictions/99999999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Vorhersage nicht gefunden"


# Ungültige Abfrageparameter überprüfen
def test_predictions_invalid_parameters():
    response_limit = c.get("/predictions?limit=600")
    response_customer = c.get("/predictions?customer_id=-5")

    assert response_limit.status_code == 422
    assert response_customer.status_code == 422


# Alle drei Vorhersagen gemeinsam testen
def test_predict_all(db_session):
    response = c.post("/predict/all", json=CUST)

    assert response.status_code == 200

    result = response.json()

    assert "campaign" in result
    assert "cluster" in result
    assert "spending" in result

    # Drei Vorhersagen in der Testdatenbank überprüfen
    assert db_session.query(Prediction).count() == 3


# Modellkennzahlen erfolgreich abrufen
def test_metrics():
    response = c.get("/metrics")

    assert response.status_code == 200

    result = response.json()

    assert "classification" in result
    assert "clustering" in result
    assert "regression" in result


# Fehlende Modelkennzahlen-Datei überprüfen
def test_metrics_file_not_found(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path)

    response = c.get("/metrics")

    assert response.status_code == 404
    assert response.json()["detail"] == "metrics.json nicht gefunden."


# Fehlendes Machine-Learning-Modell überprüfen
def test_model_not_found(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path)

    # Modellcache leeren
    main._cache.pop("test_missing", None)

    with pytest.raises(HTTPException) as exc_info:
        main.model("test_missing")

    assert exc_info.value.status_code == 503
    assert "test_missing_model.joblib" in exc_info.value.detail


# Überprüfen, ob die Datenbanksitzung geschlossen wird
def test_get_db_closes_session(monkeypatch):
    class FakeSession:
        closed = False

        def close(self):
            self.closed = True

    fake_db = FakeSession()

    monkeypatch.setattr(main, "SessionLocal", lambda: fake_db)

    generator = main.get_db()

    db = next(generator)

    assert db is fake_db
    assert fake_db.closed is False

    generator.close()

    assert fake_db.closed is True



# Rollback bei fehlgeschlagener Speicherung überprüfen
def test_save_prediction_rollback():
    fake_db = MagicMock()
    fake_db.commit.side_effect = RuntimeError("Datenbankfehler")

    with pytest.raises(RuntimeError, match="Datenbankfehler"):
        save_prediction(
            db=fake_db,
            model_type="campaign",
            result={"prediction": 1},
            customer_id=1001,
        )

    fake_db.add.assert_called_once()
    fake_db.commit.assert_called_once()
    fake_db.rollback.assert_called_once()
    fake_db.refresh.assert_not_called()


def test_save_predictions_single_commit():
    fake_db = MagicMock()

    predictions = [
        {
            "customer_id": 1001,
            "model_type": "campaign",
            "result": {"accepts_campaign": True},
        },
        {
            "customer_id": 1001,
            "model_type": "cluster",
            "result": {"cluster": 1},
        },
        {
            "customer_id": 1001,
            "model_type": "spending",
            "result": {"predicted_total_spending": 250.0},
        },
    ]

    save_predictions(fake_db, predictions)

    fake_db.add_all.assert_called_once()
    fake_db.commit.assert_called_once()
    fake_db.rollback.assert_not_called()


def test_save_predictions_rollback():
    fake_db = MagicMock()
    fake_db.commit.side_effect = RuntimeError("Datenbankfehler")

    predictions = [
        {
            "customer_id": 1001,
            "model_type": "campaign",
            "result": {"accepts_campaign": True},
        },
    ]

    with pytest.raises(RuntimeError, match="Datenbankfehler"):
        save_predictions(fake_db, predictions)

    fake_db.add_all.assert_called_once()
    fake_db.commit.assert_called_once()
    fake_db.rollback.assert_called_once()


# Fehlendes Datenbankpasswort überprüfen
def test_database_password_missing():
    env = os.environ.copy()
    env.pop("DB_PASSWORD", None)

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import app.database",
        ],
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode != 0
    assert "Die Umgebungsvariable DB_PASSWORD fehlt." in result.stderr


# Zusätzliche statistische Cluster-Analysen testen
def test_cluster_stats():
    response = c.get("/cluster/stats")

    assert response.status_code == 200

    result = response.json()

    assert "cluster_profiles" in result
    assert "campaign_tests" in result
    assert "bootstrap_stability" in result
    assert len(result["campaign_tests"]) == 6
    assert 0.0 <= result["bootstrap_stability"]["ari_mean"] <= 1.0
    assert result["bootstrap_stability"]["n_iterations"] == 30


def test_cluster_stats_file_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path)

    response = c.get("/cluster/stats")

    assert response.status_code == 404
    assert response.json()["detail"] == "cluster_stats.json nicht gefunden."


def test_cluster_stats_invalid_json(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path)

    (tmp_path / "cluster_stats.json").write_text(
        "{ invalid json }",
        encoding="utf-8",
    )

    response = c.get("/cluster/stats")

    assert response.status_code == 500
    assert response.json()["detail"] == "cluster_stats.json enthält ungültiges JSON."
