
"""Definition der Variablen für die Modelle und die API."""

# Numerische Variablen
NUMERIC = [
    "age",
    "income",
    "kidhome",
    "teenhome",
    "recency",
    "num_deals",
    "num_web",
    "num_catalog",
    "num_store",
    "web_visits_month",
]

# Kategorische Variablen
CATEGORICAL = [
    "education",
    "marital_status",
]

# Gemeinsame Variablen für Clustering und Regression
FEATURES = NUMERIC + CATEGORICAL

# Frühere Kampagnen für die Klassifikation
CAMPAIGN_FEATURES = [
    "Kampagne_1_Akzeptiert",
    "Kampagne_2_Akzeptiert",
    "Kampagne_3_Akzeptiert",
    "Kampagne_4_Akzeptiert",
    "Kampagne_5_Akzeptiert",
]

# Numerische Variablen für die Klassifikation
CLASSIFICATION_NUMERIC = NUMERIC + CAMPAIGN_FEATURES

# Alle Variablen für die Klassifikation
CLASSIFICATION_FEATURES = CLASSIFICATION_NUMERIC + CATEGORICAL

# Zuordnung der deutschen CSV-Spalten zu den API-Namen
CSV_MAP = {
    "Geburtsjahr": "birth_year",
    "Bildungsniveau": "education",
    "Familienstand": "marital_status",
    "Einkommen": "income",
    "Kinder_zu_Hause": "kidhome",
    "Teenager_zu_Hause": "teenhome",
    "Letzter_Kauf_Tage": "recency",
    "Anzahl_Rabattkäufe": "num_deals",
    "Anzahl_Webkäufe": "num_web",
    "Anzahl_Katalogkäufe": "num_catalog",
    "Anzahl_Ladeneinkäufe": "num_store",
    "Anzahl_WebBesuche_Monat": "web_visits_month",
}

# Spalten zur Berechnung der Gesamtausgaben
SPEND_COLS = [
    "Ausgaben_Wein",
    "Ausgaben_Obst",
    "Ausgaben_Fleisch",
    "Ausgaben_Fisch",
    "Ausgaben_Süßigkeiten",
    "Ausgaben_Gold",
]

# Zielvariable für die Klassifikation
TARGET_CLASSIFICATION = "Antwort_Letzte_Kampagne"

# Zielvariable für die Regression
TARGET_REGRESSION = "total_spending"

# Zuordnung der englischen Kategorien zu den deutschen CSV-Werten
EDUCATION_MAP = {
    "Basic": "Grundbildung",
    "2n Cycle": "Zweiter Studienzyklus",
    "Graduation": "Hochschulabschluss",
    "Master": "Master",
    "PhD": "Doktor",
}

MARITAL_STATUS_MAP = {
    "Married": "Verheiratet",
    "Together": "Zusammenlebend",
    "Single": "Ledig",
    "Divorced": "Geschieden",
    "Widow": "Verwitwet",
    "Alone": "Allein",
    "Absurd": "Absurd",
    "YOLO": "Man lebt nur einmal",
}
