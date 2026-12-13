
import pandas as pd

from app.database import SessionLocal
from app.models_db import Customer


# Datensatz laden
df = pd.read_csv("data/Marktkampagne.csv")

# Relevante Spalten auswählen und umbenennen
df = df[
    [
        "ID",
        "Einkommen",
        "Geburtsjahr",
        "Bildungsniveau",
        "Familienstand",
    ]
].rename(
    columns={
        "ID": "customer_id",
        "Einkommen": "income",
        "Geburtsjahr": "birth_year",
        "Bildungsniveau": "education",
        "Familienstand": "marital_status",
    }
)

# Fehlende Werte durch None ersetzen
df = df.astype(object).where(pd.notna(df), None)

# Kunden in MySQL importieren
session = SessionLocal()

try:
    # Vorhandene Kundendaten löschen
    session.query(Customer).delete(synchronize_session=False)

    # Kunden mit originalen IDs importieren
    for record in df.to_dict(orient="records"):
        customer = Customer(
            customer_id=int(record["customer_id"]),
            income=record["income"],
            birth_year=(
                int(record["birth_year"])
                if record["birth_year"] is not None
                else None
            ),
            education=record["education"],
            marital_status=record["marital_status"],
        )

        session.add(customer)

    # Änderungen speichern
    session.commit()

    print("Import erfolgreich abgeschlossen!")
    print(f"Anzahl importierter Kunden: {len(df)}")

except Exception as error:
    session.rollback()
    print("Fehler beim Import:", error)

finally:
    session.close()
