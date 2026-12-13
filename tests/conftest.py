import os

import pytest
from sqlalchemy import URL, create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models_db import Customer, Prediction
from app.main import app, get_db


# Sicherstellen, dass ausschließlich die Testdatenbank verwendet wird
TEST_DB_NAME = os.getenv("TEST_DB_NAME")

if TEST_DB_NAME != "marktkampagne_test_db":
    raise RuntimeError(
        "Pytest darf ausschließlich marktkampagne_test_db verwenden."
    )


# Verbindungsdaten der Testdatenbank laden
test_database_url = URL.create(
    "mysql+pymysql",
    username=os.environ["TEST_DB_USER"],
    password=os.environ["TEST_DB_PASSWORD"],
    host=os.environ["TEST_DB_HOST"],
    port=int(os.environ["TEST_DB_PORT"]),
    database=TEST_DB_NAME,
)

# Verbindung zur Testdatenbank erstellen
test_engine = create_engine(
    test_database_url,
    pool_pre_ping=True,
    echo=False,
)

# Eigene Datenbanksitzungen für Tests
TestingSessionLocal = sessionmaker(
    bind=test_engine,
    autoflush=False,
    autocommit=False,
)

# Testtabellen erstellen
Base.metadata.create_all(bind=test_engine)


# Datenbankabhängigkeit von FastAPI überschreiben
def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db


# Testdaten vor und nach jedem Test löschen
@pytest.fixture(autouse=True)
def clean_test_database():
    with TestingSessionLocal() as db:
        db.query(Prediction).delete(synchronize_session=False)
        db.query(Customer).delete(synchronize_session=False)
        db.commit()

    yield

    with TestingSessionLocal() as db:
        db.query(Prediction).delete(synchronize_session=False)
        db.query(Customer).delete(synchronize_session=False)
        db.commit()


# Datenbanksitzung für einzelne Tests bereitstellen
@pytest.fixture
def db_session(clean_test_database):
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
