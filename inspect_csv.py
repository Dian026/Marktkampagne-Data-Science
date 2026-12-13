import pandas as pd

# Datensatz laden
df = pd.read_csv("data/Marktkampagne.csv")

# Dimensionen des Datensatzes anzeigen
print("Dimensionen des Datensatzes:", df.shape)

# Verfügbare Spalten anzeigen
print("\nVerfügbare Spalten:")
print(df.columns.tolist())

# Erste fünf Zeilen anzeigen
print("\nErste fünf Zeilen:")
print(df.head())

# Originale Kunden-IDs überprüfen
print("\nÜberprüfung der originalen Kunden-IDs:")
print(df["ID"].head(10).tolist())

# Anzahl der eindeutigen Kunden-IDs anzeigen
print("Anzahl eindeutiger Kunden-IDs:", df["ID"].nunique())