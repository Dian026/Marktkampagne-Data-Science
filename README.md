<div align="center">

# 📊 Marktkampagne – Kundenanalyse mit Machine Learning

**Von der Datenbereinigung bis zur produktiven API: Klassifikation, Clustering und Regression für datenbasierte Marketingentscheidungen**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![KNIME](https://img.shields.io/badge/KNIME-FDD00A?style=for-the-badge&logoColor=black)

[Projektbeschreibung](#1-projektbeschreibung) ·
[Workflow](#4-end-to-end-projektworkflow) ·
[Ergebnisse](#auf-einen-blick) ·
[KNIME](#74-knime--visuelle-datenverarbeitung-und-regression) ·
[API](#9-fastapi--bereitstellung-der-machine-learning-modelle) ·
[Docker Hub](https://hub.docker.com/r/dian026/marktkampagne-api)

</div>

---

## Auf einen Blick

| | |
|---|---|
| **Datengrundlage** | 2.240 Kunden · 27 ursprüngliche Variablen |
| **Modelle** | Random Forest Classifier · K-Means (2 Cluster) · Random Forest Regressor |
| **Zusätzlich** | Regressionsmodelle mit KNIME umgesetzt und mit Python verglichen |
| **Bereitstellung** | REST-API mit FastAPI · Docker · Streamlit-Oberfläche |
| **Technologien** | Python · Pandas · NumPy · Scikit-learn · Joblib · FastAPI · Uvicorn · KNIME |

**Zentrale Ergebnisse (Abschnitt 7):**

| Modell | Aufgabe | Wichtigste Kennzahl |
|---|---|---|
| Random Forest Classifier | Kampagnenannahme vorhersagen | ROC-AUC 88,14 % · Accuracy 84,38 % |
| K-Means | Kundensegmentierung | 2 Cluster · Silhouette Score 0,2225 |
| Random Forest Regressor | Gesamtausgaben schätzen | R² 0,8777 · MAE 117,04 · RMSE 208,51 |

<!--
Screenshot der Streamlit-Anwendung (Pfad bei Bedarf anpassen):
<p align="center">
  <img src="marktkampagne_api/docs/screenshots/streamlit_02_einzelprognose_ergebnis.png" alt="Streamlit-Anwendung: Einzelprognose" width="85%">
</p>
-->

---

## Inhaltsverzeichnis

1. [Projektbeschreibung](#1-projektbeschreibung)
2. [Projektziele](#2-projektziele)
3. [Projektstruktur](#3-projektstruktur)
4. [End-to-End-Projektworkflow](#4-end-to-end-projektworkflow)
5. [Datenvorbereitung und Datenbereinigung](#5-datenvorbereitung-und-datenbereinigung)
6. [Explorative Datenanalyse (EDA)](#6-explorative-datenanalyse-eda)
7. [Feature Engineering und Modellierung](#7-feature-engineering-und-modellierung)
8. [Handlungsempfehlungen](#8-handlungsempfehlungen)
9. [FastAPI – Bereitstellung der Machine-Learning-Modelle](#9-fastapi--bereitstellung-der-machine-learning-modelle)
10. [API-Tests und Validierung](#10-api-tests-und-validierung)
11. [Grenzen der Analyse](#11-grenzen-der-analyse)
12. [Fazit und nächste Schritte](#12-fazit-und-nächste-schritte)

---

## 1. Projektbeschreibung

Dieses Projekt analysiert Kundendaten, um das Kaufverhalten, die Kundensegmente und die Reaktionen auf Marketingkampagnen besser zu verstehen.

Ziel ist es, mithilfe von Data Science und Machine Learning aussagekräftige Erkenntnisse zu gewinnen und datenbasierte Marketingentscheidungen zu unterstützen.

Das Projekt umfasst die Datenbereinigung, die explorative Datenanalyse (EDA), die Entwicklung von drei Machine-Learning-Modellen sowie deren Bereitstellung über eine REST-API mit FastAPI. Zusätzlich wurden ausgewählte Regressionsmodelle mit KNIME umgesetzt und mit den Python-Ergebnissen verglichen.

**Datengrundlage:**

- 2.240 Kunden
- 27 ursprüngliche Variablen
- Informationen zu Demografie, Einkommen, Kaufverhalten und Marketingkampagnen

<!--
Datenquelle: Herkunft und Lizenz des Datensatzes Marktkampagne.csv hier ergänzen.
-->

## 2. Projektziele

Das Projekt verfolgt fünf zentrale Ziele:

- Kundenstruktur und Kaufverhalten analysieren.
- Reaktionen auf Marketingkampagnen vorhersagen.
- Unterschiedliche Kundensegmente identifizieren.
- Gesamtausgaben anhand ausgewählter Kundenmerkmale schätzen.
- Machine-Learning-Ergebnisse mit Python und KNIME vergleichen.

## 3. Projektstruktur

Die Projektdateien sind in Analyse und technische Bereitstellung gegliedert.

```text
Projekt_Marktkampagne/
│
├── Marktkampagne/
│   ├── notebooks/
│   │   └── Jupyter Notebooks
│   │
│   ├── Knime_exports/
│   │   └── KNIME-Exportdateien
│   │
│   └── README.md
│
├── marktkampagne_api/
│   ├── app/
│   │   ├── features.py
│   │   └── main.py
│   │
│   ├── data/
│   │   └── Marktkampagne.csv
│   │
│   ├── models/
│   │   ├── classifier.joblib
│   │   ├── clusterer.joblib
│   │   ├── regressor.joblib
│   │   └── metrics.json
│   │
│   ├── tests/
│   ├── train.py
│   ├── requirements.txt
│   └── README.md
│
└── README.md
```

> **Hinweis:** Die Darstellung zeigt die wesentlichen Projektbereiche. Nicht alle temporären Dateien, Exporte und Notebooks sind aufgeführt.

## 4. End-to-End-Projektworkflow

Das Projekt folgt einem vollständigen End-to-End-Workflow: vom ursprünglichen Marktkampagnen-Datensatz über Datenbereinigung, explorative Datenanalyse und Feature Engineering bis zur Entwicklung, Bewertung und API-Bereitstellung der Machine-Learning-Modelle.

Der Workflow umfasst folgende Schritte:

1. **Datenimport:** Einlesen des ursprünglichen Datensatzes mit 2.240 Kunden und 27 Variablen.
2. **Datenaufbereitung:** Bereinigung fehlender Werte, Untersuchung von Ausreißern und Anpassung der Datentypen.
3. **Explorative Datenanalyse (EDA):** Untersuchung der Kundenstruktur, des Einkommens und des Kaufverhaltens.
4. **Feature Engineering:** Erstellung zusätzlicher Merkmale und Vorbereitung der Eingangsvariablen.
5. **Machine Learning:** Entwicklung von drei Modellen für Klassifikation, Clustering und Regression.
6. **Modellbewertung:** Überprüfung der Modellleistung anhand geeigneter Evaluationsmetriken.
7. **KNIME-Modellierung:** Umsetzung und Vergleich ausgewählter Regressionsmodelle mit KNIME Analytics Platform.
8. **Modellspeicherung:** Speicherung der trainierten Python-Modelle mit Joblib und der Kennzahlen in `metrics.json`.
9. **API-Bereitstellung:** Integration der Modelle in eine REST-API mit FastAPI.
10. **Validierung und Anwendung:** Test der API über Swagger UI und Ableitung datenbasierter Marketingempfehlungen.

```mermaid
flowchart TD
    A["Originaler Datensatz<br/>Marktkampagne.csv<br/>2.240 Kunden · 27 Variablen"]
    B["Datenanalyse und Datenbereinigung<br/>Fehlende Werte · Ausreißer<br/>Datentypen · Kategorien"]
    C["Explorative Datenanalyse (EDA)<br/>Kundenstruktur · Einkommen<br/>Kaufverhalten · Marketing"]
    D["Feature Engineering<br/>age · total_spending<br/>12 Eingangsmerkmale"]
    E["Datenvorbereitung und Preprocessing<br/>Imputation · Scaling<br/>One-Hot-Encoding"]
    F["Machine Learning"]
    G["Klassifikation<br/>Random Forest Classifier<br/>Kampagnenannahme"]
    H["Clustering<br/>K-Means<br/>Kundensegmentierung"]
    I["Regression<br/>Random Forest Regressor<br/>Gesamtausgaben"]
    J["Modellbewertung<br/>Accuracy · Precision · Recall<br/>ROC-AUC · Silhouette · R² · MAE · RMSE"]
    K["Modellspeicherung<br/>Joblib · metrics.json"]
    L["API-Bereitstellung<br/>FastAPI · Uvicorn"]
    M["API-Tests und Validierung<br/>Swagger UI · Health Check<br/>Einzel- und Batch-Vorhersagen"]
    N["Ergebnisse und Handlungsempfehlungen<br/>Kundenbindung · Kampagnenoptimierung<br/>Kundenreaktivierung"]

    A --> B --> C --> D --> E --> F
    F --> G & H & I
    G & H & I --> J
    J --> K --> L --> M --> N

    classDef daten fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef ml fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef api fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef ergebnis fill:#f3e8ff,stroke:#9333ea,color:#581c87

    class A,B,C,D,E daten
    class F,G,H,I,J ml
    class K,L,M api
    class N ergebnis
```

## 5. Datenvorbereitung und Datenbereinigung

Vor der Modellierung wurde der Datensatz systematisch auf fehlende Werte, Ausreißer, Datentypen und ungewöhnliche Kategorien untersucht.

### 5.1 Durchgeführte Maßnahmen

| Problem | Durchgeführte Maßnahme |
|---|---|
| 24 fehlende Einkommenswerte | Ersetzung durch den Median von 51.381,50 |
| Einkommen von 666.666 (ID 9432) | Als möglicher Eingabefehler identifiziert und durch den Median ersetzt |
| Sieben weitere hohe Einkommenswerte | Beibehalten und dokumentiert |
| Datumsformat | Konvertierung mit dem Format `%d-%m-%Y` |
| Drei Alterswerte über 100 Jahre | Beibehalten und dokumentiert |
| Vier ungewöhnliche Familienstand-Einträge | Nicht aussagekräftige Kategorien als fehlende Werte gekennzeichnet |

**Begründung:** Statistische Ausreißer wurden nicht automatisch als Fehler behandelt. Die Bereinigung erfolgte unter Berücksichtigung der jeweiligen Dateninhalte.

### 5.2 Ergebnis der Datenbereinigung

| Kennzahl | Ergebnis |
|---|---:|
| Kunden | 2.240 |
| Ursprüngliche Variablen | 27 |
| Doppelte Zeilen | 0 |
| Fehlende Einkommenswerte nach Bereinigung | 0 |
| Verbleibende fehlende Werte beim Familienstand | 4 |

Zusätzlich wurden die Datentypen angepasst:

- `Datum_Kunde`: `datetime64[us]`
- `Einkommen`: `float64`

**Ergebnis:** Alle 2.240 Kundendatensätze und 27 ursprünglichen Variablen blieben erhalten.

## 6. Explorative Datenanalyse (EDA)

Die explorative Datenanalyse untersucht die wichtigsten Eigenschaften der Kunden und ihr Kaufverhalten.

**Analyseschwerpunkte:**

- Alters- und Einkommensverteilung
- Kundenstruktur und Familienstand
- Ausgaben nach Produktgruppen
- Kaufverhalten über verschiedene Einkaufskanäle
- Zusammenhang zwischen Kundenmerkmalen und Marketingkampagnen

### 6.1 Zentrale Erkenntnisse

- Rund 75 % der Kunden sind zwischen 30 und 59 Jahre alt.
- Die Altersgruppe von 40 bis 49 Jahren ist am stärksten vertreten.
- Die durchschnittliche Anzahl der Ladenkäufe liegt bei etwa 5,8.
- Bei Webkäufen liegt der Durchschnitt bei etwa 4,1 und bei Katalogkäufen bei etwa 2,7.
- Wein und Fleisch gehören zu den ausgabenstärksten Produktgruppen.

## 7. Feature Engineering und Modellierung

Für die Modellierung wurden zusätzliche Merkmale erstellt:

- `age`: Kundenalter, berechnet anhand des Geburtsjahres.
- `total_spending`: Summe der sechs Ausgabenkategorien.

Insgesamt wurden zwölf Eingangsmerkmale verwendet.

| Numerische Merkmale | Kategoriale Merkmale |
|---|---|
| `age` · `income` · `kidhome` · `teenhome` · `recency` · `num_deals` · `num_web` · `num_catalog` · `num_store` · `web_visits_month` | `education` · `marital_status` |

Die sechs ursprünglichen Ausgabenkategorien wurden nicht als Eingangsmerkmale für die Vorhersage der Gesamtausgaben verwendet, um Target Leakage zu vermeiden.

### 7.1 Klassifikation – Marketingkampagnen

**Ziel:** Vorhersage, ob ein Kunde eine Marketingkampagne annimmt.

**Verwendetes Modell:** `RandomForestClassifier`

Das Modell wurde mit Trainings- und Testdaten entwickelt und anhand verschiedener Klassifikationsmetriken bewertet.

| Kennzahl | Ergebnis |
|---|---:|
| Accuracy | 84,38 % |
| Precision | 48,39 % |
| Recall | 67,16 % |
| F1-Score | 56,25 % |
| ROC-AUC | 88,14 % |

**Interpretation:**

Der ROC-AUC-Wert von 0,8814 zeigt eine gute Fähigkeit des Modells, zwischen Kunden mit und ohne positive Kampagnenreaktion zu unterscheiden.

Die Precision von 48,39 % zeigt jedoch, dass ein Teil der positiven Vorhersagen falsch ist. Deshalb sollte das Modell als Unterstützung bei der Zielgruppenauswahl eingesetzt werden. Die Vorhersagen sollten vor einer Kampagne auch unter wirtschaftlichen Gesichtspunkten bewertet werden.

### 7.2 Clustering – Kundensegmentierung

**Ziel:** Identifikation unterschiedlicher Kundensegmente anhand ihrer Eigenschaften und ihres Kaufverhaltens.

**Verwendetes Modell:** `KMeans` mit zwei Clustern.

| Kennzahl | Ergebnis |
|---|---:|
| Anzahl der Cluster | 2 |
| Anzahl der Kunden | 2.240 |
| Cluster 0 | 1.106 |
| Cluster 1 | 1.134 |
| Silhouette Score | 0,2225 |

**Interpretation:**

Die Kunden verteilen sich relativ gleichmäßig auf beide Cluster. Der Silhouette Score von 0,2225 zeigt jedoch, dass die Trennung zwischen den Segmenten begrenzt ist.

Die Cluster können als erste Grundlage für eine zielgruppenspezifische Marketingstrategie dienen. Ihre Eigenschaften sollten anhand der jeweiligen Kundenmerkmale interpretiert werden.

### 7.3 Regression – Schätzung der Kundenausgaben

**Ziel:** Schätzung der gesamten Kundenausgaben (`total_spending`) anhand ausgewählter Kundenmerkmale.

**Verglichene Modelle:**

- Linear Regression
- Random Forest Regressor

Die sechs einzelnen Ausgabenspalten wurden nicht als Eingangsvariablen verwendet, um Target Leakage zu vermeiden.

**Ergebnisse der finalen API-Modellbewertung:**

| Kennzahl | Ergebnis |
|---|---:|
| R² | 0,8777 |
| MAE | 117,04 |
| RMSE | 208,51 |

**Interpretation:**

Das Random-Forest-Regressionsmodell erreicht einen R²-Wert von 0,8777. Damit erklärt es rund 87,77 % der Variation der Gesamtausgaben im ausgewerteten Testdatensatz.

Der durchschnittliche absolute Vorhersagefehler beträgt 117,04 monetäre Einheiten. Der RMSE von 208,51 weist auf größere einzelne Vorhersagefehler hin.

### 7.4 KNIME – Visuelle Datenverarbeitung und Regression

Neben der Python-Implementierung wurde die Regressionsanalyse mit der KNIME Analytics Platform umgesetzt.

Ziel war es, ausgewählte Machine-Learning-Modelle visuell aufzubauen, ihre Ergebnisse zu bewerten und mit den Python-Modellen zu vergleichen.

**Technologien und Arbeitsumgebung:**

- KNIME Analytics Platform
- CSV-Datenimport
- Visuelle Workflow-Modellierung
- Lineare Regression
- Random Forest Regression
- Modellbewertung und Ergebnisvergleich

#### 7.4.1 Datenimport und Datenprüfung

Als Grundlage diente die vorbereitete Datei:

`Marktkampagne_train_test_sortiert.csv`

Die Datei enthält:

- 2.240 Datensätze
- 28 Spalten
- 27 ursprüngliche Variablen und die berechnete Zielvariable `Gesamtausgaben`

Vor der Modellierung wurden die Datenstruktur, die Spalten und die Zielvariable kontrolliert.

#### 7.4.2 Trainings- und Testdaten

Für die KNIME-Auswertung wurde die bereits festgelegte Aufteilung der Daten verwendet.

| Datensatz | Anzahl | Anteil |
|---|---:|---:|
| Trainingsdaten | 1.792 | 80 % |
| Testdaten | 448 | 20 % |
| Gesamt | 2.240 | 100 % |

Dadurch konnten die Modelle anhand derselben vorbereiteten Datenbasis ausgewertet werden.

#### 7.4.3 Umsetzung der Regressionsmodelle

In KNIME wurden zwei Regressionsansätze umgesetzt:

**1. Lineare Regression**

Die lineare Regression dient als Vergleichsmodell. Sie untersucht den linearen Zusammenhang zwischen den verwendeten Eingangsmerkmalen und den Gesamtausgaben.

**2. Random Forest Regression**

Der Random-Forest-Regressor kombiniert mehrere Entscheidungsbäume. Dadurch können auch komplexere Zusammenhänge zwischen Kundenmerkmalen und Gesamtausgaben modelliert werden.

#### 7.4.4 Modellbewertung

Die beiden Modelle wurden anhand der folgenden Kennzahlen bewertet:

| Kennzahl | Bedeutung |
|---|---|
| R² | Anteil der erklärten Varianz |
| MAE | Durchschnittlicher absoluter Vorhersagefehler |
| RMSE | Wurzel des mittleren quadratischen Vorhersagefehlers |

Ein höherer R²-Wert sowie niedrigere MAE- und RMSE-Werte sprechen für eine bessere Vorhersageleistung.

#### 7.4.5 KNIME-Workflow

Der KNIME-Workflow umfasst den Import der vorbereiteten Daten, die Modellierung und die Bewertung der Vorhersagen.

```mermaid
flowchart TD
    A["CSV Reader<br/>Marktkampagne_train_test_sortiert.csv"]
    B["Datenprüfung<br/>2.240 Datensätze · 28 Spalten"]
    C["Vorbereitete Trainings- und Testdaten<br/>80 % / 20 %"]
    D["Lineare Regression"]
    E["Random Forest Regression"]
    F["Modellbewertung<br/>R² · MAE · RMSE"]
    G["Ergebnisvergleich<br/>Python vs. KNIME"]

    A --> B --> C
    C --> D
    C --> E
    D --> F
    E --> F
    F --> G
```

#### 7.4.6 Vergleich der Python- und KNIME-Ergebnisse

Die Ergebnisse der beiden Werkzeuge wurden gegenübergestellt:

| Modell | Tool | R² | MAE | RMSE |
|---|---|---:|---:|---:|
| Lineare Regression | Python | 0,7707 | 193,08 | 285,54 |
| Lineare Regression | KNIME | 0,7695 | 192,05 | 286,56 |
| Random Forest | Python | 0,8773 | 117,34 | 208,89 |
| Random Forest | KNIME | 0,8788 | 115,94 | 207,55 |

#### 7.4.7 Bewertung der Ergebnisse

Der Random-Forest-Regressor erzielt sowohl in Python als auch in KNIME die besten Ergebnisse.

Im direkten Vergleich erreicht KNIME für den Random Forest einen R²-Wert von 0,8788 und einen RMSE von 207,55. Damit sind die Ergebnisse in dieser Auswertung leicht besser als die Python-Ergebnisse.

Auch die lineare Regression liefert in beiden Werkzeugen ähnliche Kennzahlen.

**Erkenntnisse aus dem Vergleich:**

- Beide Werkzeuge liefern vergleichbare Ergebnisse.
- Random Forest erzielt eine bessere Vorhersageleistung als die lineare Regression.
- KNIME ermöglicht eine visuelle Umsetzung und Bewertung der Regressionsmodelle.
- Python bietet zusätzliche Möglichkeiten zur Programmierung, Datenanalyse und Integration in technische Anwendungen.

> **Hinweis:** Die Vergleichswerte aus diesem Abschnitt stammen aus einer separaten Python-KNIME-Auswertung. Sie sind nicht mit den Kennzahlen der finalen API-Modellbewertung aus Abschnitt 7.3 gleichzusetzen.

## 8. Handlungsempfehlungen

Aus den Analyseergebnissen lassen sich drei zentrale Maßnahmen ableiten:

1. **Kundenbindung stärken:** Kunden des Clusters 1 mit personalisierten Angeboten und passenden Produktempfehlungen ansprechen.
2. **Kampagnen gezielter planen:** Das Klassifikationsmodell zur Vorauswahl potenzieller Kunden nutzen. Dabei sollten Fehlalarme und Kampagnenkosten berücksichtigt werden.
3. **Kunden reaktivieren:** Für Kunden des Clusters 0 geeignete Einstiegs- und Reaktivierungsangebote testen.

**Vorschlag:** Eine Pilotkampagne mit ausgewählten Kundengruppen durchführen und die Wirkung anhand klarer Kennzahlen wie Kampagnenannahme, Kaufhäufigkeit und Umsatzbeitrag evaluieren.

## 9. FastAPI – Bereitstellung der Machine-Learning-Modelle

Die trainierten Python-Modelle werden über eine REST-API mit FastAPI bereitgestellt.

Die API ermöglicht Einzelvorhersagen, kombinierte Vorhersagen und Batch-Vorhersagen.

> **Docker & Oberfläche:** Das API-Image ist auf Docker Hub veröffentlicht ([`dian026/marktkampagne-api`](https://hub.docker.com/r/dian026/marktkampagne-api), Tags `1.0` und `latest`). Die Streamlit-Oberfläche und der Betrieb mit Docker Compose sind im README von `marktkampagne_api/` beschrieben.

### 9.1 Projektkomponenten

- `train.py`: Training der drei Machine-Learning-Modelle.
- `app/features.py`: Definition und Verwaltung der Modellmerkmale.
- `app/main.py`: Implementierung der FastAPI-Endpunkte.
- `models/`: Speicherung der trainierten Modelle.
- `models/metrics.json`: Speicherung der Evaluationsmetriken.

### 9.2 Verfügbare API-Endpunkte

| Methode | Endpunkt | Funktion |
|---|---|---|
| GET | `/health` | Überprüfung des API- und Modellstatus |
| GET | `/metrics` | Abruf der Modellkennzahlen |
| POST | `/predict/campaign` | Vorhersage der Kampagnenannahme |
| POST | `/predict/cluster` | Zuordnung zu einem Kundensegment |
| POST | `/predict/spending` | Schätzung der Gesamtausgaben |
| POST | `/predict/all` | Alle drei Vorhersagen für einen Kunden |
| POST | `/predict/batch` | Alle drei Vorhersagen für mehrere Kunden |

### 9.3 API starten

Die folgenden Befehle werden im API-Projektverzeichnis `marktkampagne_api/` ausgeführt.

**Schritt 1: Virtuelle Umgebung erstellen**

```bash
python -m venv .venv
```

**Schritt 2: Virtuelle Umgebung aktivieren (Windows)**

```bash
.venv\Scripts\activate
```

**Schritt 3: Abhängigkeiten installieren**

```bash
pip install -r requirements.txt
```

**Schritt 4: Modelle trainieren**

```bash
python train.py
```

Die trainierten Modelle und ihre Kennzahlen werden im Ordner `models/` gespeichert.

**Schritt 5: API starten**

```bash
python -m uvicorn app.main:app --reload
```

### 9.4 Interaktive API-Dokumentation

Nach dem Start ist die API unter folgenden Adressen erreichbar:

- **Swagger UI:** http://127.0.0.1:8000/docs
- **API-Status:** http://127.0.0.1:8000/health
- **Modellkennzahlen:** http://127.0.0.1:8000/metrics

## 10. API-Tests und Validierung

Die API wurde über Swagger UI getestet.

**Bestätigte Testergebnisse:**

| Endpunkt | HTTP-Status | Ergebnis |
|---|---:|---|
| `GET /health` | 200 | ✅ Erfolgreich |
| `GET /metrics` | 200 | ✅ Erfolgreich |
| `POST /predict/campaign` | 200 | ✅ Erfolgreich |
| `POST /predict/cluster` | 200 | ✅ Erfolgreich |
| `POST /predict/batch` | 200 | ✅ Erfolgreich |

Die Endpunkte `POST /predict/spending` und `POST /predict/all` sind implementiert. Ihre individuellen Testergebnisse müssen noch separat bestätigt werden.

**Ergebnis des Health-Checks:**

```json
{
    "status": "ok",
    "models": {
        "classification": true,
        "clustering": true,
        "regression": true
    }
}
```

Der Health-Check bestätigt, dass alle drei Machine-Learning-Modelle erfolgreich geladen wurden.

**Beispiel einer Batch-Vorhersage:**

Die API kann mehrere Kunden gleichzeitig verarbeiten und liefert für jeden Kunden:

- die vorhergesagte Kampagnenannahme und deren Wahrscheinlichkeit,
- die zugehörige Kundensegmentierung,
- die geschätzten Gesamtausgaben.

## 11. Grenzen der Analyse

Bei der Interpretation der Ergebnisse müssen einige Einschränkungen berücksichtigt werden:

- Die Analyse basiert auf einem Datensatz mit 2.240 Kunden.
- Die Precision des Klassifikationsmodells ist noch verbesserungsfähig.
- Die Trennung der Kundensegmente durch K-Means ist begrenzt.
- Die Regressionsergebnisse beziehen sich auf die im Datensatz verwendeten monetären Einheiten.
- Nicht erfasste Faktoren können das tatsächliche Kaufverhalten beeinflussen.
- Die Modellleistung kann sich bei neuen Kundendaten verändern.
- Die Ergebnisse zeigen statistische Zusammenhänge, aber keine kausalen Wirkungen.
- Die Regression schätzt Kundenausgaben und stellt keine zeitliche Umsatzprognose dar.
- Die Python-KNIME-Vergleichswerte können aufgrund unterschiedlicher Implementierungen und Modellkonfigurationen leicht voneinander abweichen.

## 12. Fazit und nächste Schritte

Das Projekt zeigt, wie Data Science und Machine Learning zur Analyse des Kundenverhaltens und zur Unterstützung von Marketingentscheidungen eingesetzt werden können.

Durch die Kombination aus explorativer Datenanalyse, Klassifikation, Clustering und Regression konnten unterschiedliche Kundenmerkmale untersucht, Kundensegmente identifiziert und Gesamtausgaben geschätzt werden.

Die zusätzliche Umsetzung der Regressionsmodelle mit KNIME ermöglichte einen direkten Vergleich zwischen programmierter und visueller Machine-Learning-Modellierung. Die Ergebnisse zeigen, dass beide Werkzeuge in dieser Auswertung eine vergleichbare Vorhersagequalität erreichen.

Mit FastAPI wurden die trainierten Python-Modelle zusätzlich als REST-API bereitgestellt. Die bestätigten API-Tests zeigen, dass die Modelle erfolgreich geladen werden und Vorhersagen über Swagger UI bereitstellen können.

**Nächste Schritte:**

- Klassifikationsmodell weiter optimieren.
- Kundensegmente genauer untersuchen.
- Pilotkampagnen mit ausgewählten Kundengruppen durchführen.
- Ergebnisse anhand von Kampagnenannahme, Kaufhäufigkeit und Umsatzbeitrag messen.
- Modellleistung regelmäßig mit neuen Daten überprüfen.

Damit verbindet das Projekt Datenaufbereitung, explorative Analyse, Machine Learning, visuelle Modellierung mit KNIME, Modellbewertung und die praktische Bereitstellung von Prognosemodellen.

---

<div align="center">

**Technologien:** Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Joblib · FastAPI · Uvicorn · Jupyter Notebook · KNIME Analytics Platform

**Projektbereiche:** Data Science · Machine Learning · Customer Analytics · Marketing Analytics · Regression · Klassifikation · Clustering · REST API

<!--
**Autor:** Mamadou Dian Diallo · [GitHub](https://github.com/Dian026)
-->

</div>
