# Marktkampagne – Machine Learning Anwendung

![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E)
![MySQL](https://img.shields.io/badge/Datenbank-MySQL-4479A1)
![Docker](https://img.shields.io/badge/Deployment-Docker%20Compose-2496ED)
![Tests](https://img.shields.io/badge/Tests-27%20passed-brightgreen)

Machine-Learning-Anwendung zur Kundenanalyse im Marketing: Kampagnenannahme vorhersagen, Kunden segmentieren und Kundenausgaben schätzen. Die Modelle werden über eine REST-API (FastAPI) und eine Streamlit-Oberfläche bereitgestellt, Vorhersagen werden in MySQL gespeichert, der Start erfolgt mit Docker Compose.

> **English summary:** End-to-end machine-learning application for marketing analytics: three scikit-learn models (campaign-acceptance classification, K-Means customer segmentation, total-spending regression) served by a FastAPI REST API with a MySQL prediction history and a Streamlit interface. Covered by 27 passing automated tests and runnable with Docker Compose.

## Highlights

| Bereich | Ergebnis |
|---|---|
| Geschäftlicher Nutzen | Top 20 % der Kunden erreichen 68,42 % der Akzeptierungen (Lift 3,41) |
| Klassifikation: Kampagnenannahme | ROC-AUC 0,8816 · Recall 0,7018 · Accuracy 0,8192 |
| Clustering: Kundensegmente | 2 Cluster · Silhouette Score 0,2289 · Bootstrap-ARI Ø 0,9300 |
| Regression: Gesamtausgaben | R² 0,7509 · MAE 203,80 |
| Statistik | Fisher-Exakt-Tests mit Bonferroni-Korrektur: 5 von 6 Kampagnen signifikant |
| Erklärbarkeit | Feature Importance für 17 Eingangsmerkmale des Klassifikationsmodells |
| Qualitätssicherung | 27 automatisierte Tests (Pytest), 27 bestanden, 0 fehlgeschlagen (15.12.2026) |
| Bereitstellung | FastAPI · Streamlit · MySQL · Docker Compose |

*Die Modellbewertung erfolgt mit `GroupShuffleSplit` (80 % Training, 20 % Test). Identische Kundenprofile werden anhand ihrer Modellvariablen gruppiert und nicht auf Trainings- und Testdaten verteilt. Dadurch wird eine Überschneidung identischer Profile zwischen beiden Datensätzen vermieden. Details in [Abschnitt 7.3](#73-ergebnisse-der-modellbewertung).*

![Streamlit-Oberfläche](docs/screenshots/streamlit_02_einzelprognose_ergebnis.png)

<details>
<summary>Weitere Screenshots der Streamlit-Oberfläche</summary>

### Einzelprognose

![Formular zur Einzelprognose](docs/screenshots/streamlit_01_einzelprognose_formular.png)

### Batch-Analyse und Vorhersageverlauf

![Batch-Analyse (CSV)](docs/screenshots/streamlit_03_batch_csv.png)

![Vorhersage-Historie (MySQL)](docs/screenshots/streamlit_04_verlauf_alle_vorhersagen.png)

![Neueste Vorhersagen](docs/screenshots/streamlit_05_verlauf_neueste_vorhersagen.png)

### Modellkennzahlen und Evaluation

![Modellkennzahlen Klassifikation](docs/screenshots/streamlit_06_modellkennzahlen_klassifikation.png)

![Modellkennzahlen Clustering und Regression](docs/screenshots/streamlit_07_modellkennzahlen_clustering_regression.png)

![Gains- und Lift-Analyse](docs/screenshots/streamlit_08_gains_lift_analyse.png)

### Feature Importance

![Feature Importance](docs/screenshots/streamlit_09_feature_importance.png)

### Clusteranalyse

![Clusterprofile](docs/screenshots/streamlit_10_clusteranalyse_profile.png)

![Clusterempfehlungen](docs/screenshots/streamlit_11_clusteranalyse_empfehlungen.png)

![Kampagnenannahme nach Cluster](docs/screenshots/streamlit_12_clusteranalyse_kampagnenannahme.png)

![Stabilität der Cluster](docs/screenshots/streamlit_13_clusteranalyse_stabilitaet.png)

</details>

## Schnellstart mit Docker Compose

**Voraussetzungen:** Docker Desktop sowie ein laufender MySQL-Server mit der Datenbank `marktkampagne_db`, den Tabellen und den Kundendaten (siehe [Abschnitt 5.5](#55-datenbank-konfigurieren) und [Abschnitt 8](#8-mysql-datenbank)).

### Anwendung starten

Die `.env.example`-Datei kopieren und die Zugangsdaten für den MySQL-Server in `.env` eintragen:

```powershell
Copy-Item .env.example .env
```

Anschließend beide Dienste starten:

```powershell
docker compose up -d --build
```

### Verfügbare Dienste

| Dienst | Beschreibung | Adresse |
|---|---|---|
| Streamlit | Benutzeroberfläche für Vorhersagen und Auswertungen | [http://localhost:8501](http://localhost:8501) |
| FastAPI | REST-API und interaktive API-Dokumentation | [http://localhost:8000/docs](http://localhost:8000/docs) |

### Systemarchitektur

```mermaid
flowchart LR
    U["Browser"] --> S["Streamlit<br/>Port 8501"]
    S -->|HTTP| A["FastAPI<br/>Port 8000"]
    A --> M["ML-Modelle<br/>Joblib"]
    A --> D[("MySQL<br/>Vorhersage-Historie")]
```

Weitere Informationen: [Abschnitt 10](#10-docker-containerisierung-und-bereitstellung).

## Docker Hub – Image herunterladen und starten

Das FastAPI-Docker-Image ist öffentlich auf Docker Hub verfügbar:

[Docker Hub – dian026/marktkampagne-api](https://hub.docker.com/r/dian026/marktkampagne-api)

**1. Image herunterladen**

```powershell
docker pull dian026/marktkampagne-api:1.0
```

**2. Umgebungsvariablen konfigurieren**

Die Datei `.env.example` als `.env` kopieren und die Zugangsdaten für den MySQL-Server eintragen:

```powershell
Copy-Item .env.example .env
```

Mindestens folgende Variablen müssen korrekt gesetzt sein:

- `DB_USER`
- `DB_PASSWORD`
- `DB_NAME`
- `DB_PORT`

**3. API-Container starten**

```powershell
docker run -d `
  --name marktkampagne-api `
  --restart unless-stopped `
  --add-host=host.docker.internal:host-gateway `
  --env-file .env `
  -e DB_HOST=host.docker.internal `
  -p 127.0.0.1:8000:8000 `
  dian026/marktkampagne-api:1.0
```

**4. API überprüfen**

- Swagger UI: http://localhost:8000/docs
- Health Check: http://localhost:8000/health

**Hinweis:** Beide Docker-Images sind öffentlich auf Docker Hub verfügbar. Für den gemeinsamen Betrieb von FastAPI und Streamlit wird Docker Compose empfohlen. Compose richtet das interne Netzwerk automatisch ein und verbindet Streamlit mit der API über `http://api:8000`.

Die Images können auch separat heruntergeladen werden:

```powershell
docker pull dian026/marktkampagne-api:1.0
docker pull dian026/marktkampagne-streamlit:1.0
```

Für den gemeinsamen Start aus dem Projektverzeichnis:

```powershell
docker compose up -d
```

Voraussetzung ist eine korrekt konfigurierte `.env`-Datei mit den Zugangsdaten für den MySQL-Server.

Falls der API-Port 8000 bereits durch einen anderen Container belegt ist, muss dieser zunächst gestoppt werden.

## Inhaltsverzeichnis

1. [Projektbeschreibung](#1-projektbeschreibung)
2. [Technologien](#2-technologien)
3. [Projektstruktur](#3-projektstruktur)
4. [Verfügbare API-Endpunkte](#4-verfügbare-api-endpunkte)
5. [Installation und Inbetriebnahme](#5-installation-und-inbetriebnahme)
6. [Interaktive API-Dokumentation](#6-interaktive-api-dokumentation)
7. [Datenverarbeitung und Modellarchitektur](#7-datenverarbeitung-und-modellarchitektur)
8. [MySQL-Datenbank](#8-mysql-datenbank)
9. [Automatisierte Tests](#9-automatisierte-tests)
10. [Docker: Containerisierung und Bereitstellung](#10-docker-containerisierung-und-bereitstellung)
11. [Projektstatus, Ergebnisse und geschäftlicher Mehrwert](#11-projektstatus-ergebnisse-und-geschäftlicher-mehrwert)

## 1. Projektbeschreibung

Diese Anwendung ermöglicht die Analyse von Kundendaten und die Unterstützung datenbasierter Marketingentscheidungen.

Das Projekt besteht aus einer REST-API mit FastAPI und einer interaktiven Benutzeroberfläche mit Streamlit. Drei trainierte Machine-Learning-Modelle übernehmen die Kampagnenprognose, Kundensegmentierung und Prognose der Kundenausgaben.

Die Anwendung speichert Vorhersagen in einer MySQL-Datenbank und kann mit Docker Compose gestartet werden.


### Datenquelle

Der für dieses Projekt verwendete CSV-Datensatz basiert auf dem Kaggle-Datensatz **„Customer Personality Analysis“**.

**Originalquelle:**  
[Customer Personality Analysis – Kaggle](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)

**Datenaufbereitung und Anpassungen:**
- Der ursprüngliche Datensatz wurde ins Deutsche übersetzt.
- Die Daten wurden leicht angepasst.
- Die verwendete CSV-Datei dient als Grundlage für die Datenanalyse und die Entwicklung der Machine-Learning-Modelle.

**Hinweis:** Die verwendete CSV-Datei ist keine unveränderte Kopie des ursprünglichen Kaggle-Datensatzes.


### Verwendete Machine-Learning-Modelle

- **RandomForestClassifier:** Vorhersage, ob ein Kunde eine Marketingkampagne annehmen wird, einschließlich der entsprechenden Wahrscheinlichkeit.
- **KMeans:** Segmentierung der Kunden in zwei Gruppen anhand von 12 demografischen Merkmalen, Kundenprofilen und Verhaltensvariablen.
- **RandomForestRegressor:** Vorhersage der gesamten Kundenausgaben.

## 2. Technologien

| Technologie | Verwendung |
|---|---|
| Python | Programmiersprache |
| FastAPI | Entwicklung der REST-API |
| Scikit-learn | Machine Learning |
| Pandas / NumPy | Datenverarbeitung |
| SQLAlchemy | Datenbankzugriff und ORM |
| MySQL | Speicherung von Kunden- und Vorhersagedaten |
| PyMySQL | Verbindung zwischen Python und MySQL |
| Pytest | Automatisierte Tests |
| pytest-cov | Messung der Testabdeckung |
| Docker | Containerisierung und Bereitstellung |
| Uvicorn | ASGI-Server |
| Streamlit | Interaktive Benutzeroberfläche und Datenvisualisierung |

## 3. Projektstruktur

```text
marktkampagne_api/
│
├── app/
│   ├── __init__.py
│   ├── database.py
│   ├── features.py
│   ├── main.py
│   ├── models_db.py
│   └── schemas.py
│
├── data/
│   └── Marktkampagne.csv
│
├── models/
│   ├── classification_model.joblib
│   ├── clustering_model.joblib
│   ├── regression_model.joblib
│   ├── cluster_stats.json
│   ├── gains.json
│   └── metrics.json
│
├── tests/
│   ├── conftest.py
│   └── test_api.py
│
├── streamlit_app/
│   ├── app.py
│   ├── Dockerfile
│   └── requirements.txt
│
├── docs/
│   ├── BETRIEB.md
│   └── Datenbankkontrolle_Marktkampagne.sql
│
├── create_tables.py
├── db_connection_check.py
├── import_customers.py
├── inspect_csv.py
├── recalculate_cluster_stats.py
├── train.py
│
├── docker-compose.yml
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .env.example
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## 4. Verfügbare API-Endpunkte



### Vorhersagen

| Methode | Endpoint | Beschreibung |
|---|---|---|
| POST | `/predict/campaign` | Vorhersage der Kampagnenakzeptanz und der zugehörigen Wahrscheinlichkeit |
| POST | `/predict/cluster` | Zuordnung eines Kunden zu einem der zwei Cluster |
| POST | `/predict/spending` | Schätzung der gesamten Kundenausgaben |
| POST | `/predict/all` | Durchführung aller drei Vorhersagen für einen Kunden |
| POST | `/predict/batch` | Durchführung aller drei Vorhersagen für mehrere Kunden |

### Weitere Endpunkte

| Methode | Endpoint | Beschreibung |
|---|---|---|
| GET | `/health` | Überprüfung des API-Status und des Modellstatus |
| GET | `/metrics` | Abruf der Leistungskennzahlen der Modelle |
| GET | `/feature-importance` | Abruf der aggregierten Feature Importances der 17 ursprünglichen Eingangsmerkmale |
| GET | `/gains` | Abruf der kumulativen Gains-Kurve und der Lift-Analyse |
| GET | `/cluster/stats` | Abruf zusätzlicher statistischer Analysen der Kundensegmentierung |
| GET | `/predictions` | Abruf aller gespeicherten Vorhersagen |
| GET | `/predictions/latest` | Abruf der neuesten gespeicherten Vorhersagen |
| GET | `/predictions/{prediction_id}` | Abruf einer einzelnen Vorhersage anhand ihrer ID |

## 5. Installation und Inbetriebnahme

Die folgenden Schritte werden im Hauptverzeichnis `marktkampagne_api/` ausgeführt.

### 5.1 Virtuelle Umgebung erstellen

Voraussetzung ist eine installierte Python-Version und der Python Launcher unter Windows.

```powershell
py -m venv .venv
```

### 5.2 Virtuelle Umgebung aktivieren (Windows)

```powershell
.\.venv\Scripts\Activate.ps1
```

Alternativ können die Befehle direkt über den Python-Interpreter der virtuellen Umgebung ausgeführt werden.

### 5.3 Abhängigkeiten installieren

Die Hauptabhängigkeiten installieren:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Für die Entwicklung und das Testen können zusätzlich die Entwicklungsabhängigkeiten installiert werden:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

### 5.4 Machine-Learning-Modelle trainieren

Zunächst sicherstellen, dass sich die Datei `Marktkampagne.csv` im Verzeichnis `data/` befindet.

Anschließend das Training starten:

```powershell
.\.venv\Scripts\python.exe train.py
```

Das Trainingsskript übernimmt die Datenvorbereitung, das Training und die Evaluation der drei Modelle.

Die trainierten Modelle werden im Verzeichnis `models/` gespeichert. Die Leistungskennzahlen werden in `models/metrics.json` abgelegt.

### 5.5 Datenbank konfigurieren

Die API verwendet MySQL zur Speicherung von Kundendaten und Vorhersagen.

Vor dem Start müssen folgende Voraussetzungen erfüllt sein:

- MySQL Server ist installiert und gestartet.
- Die Datenbank `marktkampagne_db` wurde erstellt.
- Die erforderlichen Tabellen sind vorhanden.
- Die Tabelle `customers` enthält die Kundendaten, die für Vorhersagen verwendet werden sollen.

Folgende Umgebungsvariablen werden benötigt:

| Variable | Beschreibung | Lokaler Betrieb |
|---|---|---|
| `DB_USER` | MySQL-Benutzer | Eigener MySQL-Benutzer |
| `DB_PASSWORD` | MySQL-Passwort | Eigenes Passwort |
| `DB_HOST` | MySQL-Serveradresse | `localhost` |
| `DB_PORT` | MySQL-Port | `3306` |
| `DB_NAME` | Name der Datenbank | `marktkampagne_db` |

**Beispiel für PowerShell unter Windows:**

```powershell
$env:DB_USER = "root"
$env:DB_HOST = "localhost"
$env:DB_PORT = "3306"
$env:DB_NAME = "marktkampagne_db"

$securePassword = Read-Host "MySQL-Passwort" -AsSecureString
$env:DB_PASSWORD = [System.Net.NetworkCredential]::new("", $securePassword).Password
```

Die Werte müssen an die eigene MySQL-Konfiguration angepasst werden.

**Sicherheitshinweis:** Das Passwort darf nicht direkt im Quellcode gespeichert oder in GitHub veröffentlicht werden. Für einen produktiven Einsatz sollte ein eigener MySQL-Benutzer mit den erforderlichen Berechtigungen verwendet werden, statt den Benutzer `root` einzusetzen.

Für automatisierte Tests wird eine separate Testdatenbank verwendet. Die Konfiguration wird in Abschnitt 9 beschrieben.

### 5.6 API starten

Die API in einem ersten PowerShell-Terminal starten:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Die API ist anschließend unter folgender Adresse erreichbar:

`http://127.0.0.1:8000`

### 5.7 Streamlit lokal starten

Die Streamlit-Oberfläche benötigt eine laufende API.

**Schritt 1 – Streamlit-Abhängigkeiten installieren**

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\streamlit_app\requirements.txt
```

**Schritt 2 – FastAPI starten**

Die API muss in einem ersten PowerShell-Terminal laufen (siehe Abschnitt 5.6).

**Schritt 3 – Streamlit starten**

In einem zweiten PowerShell-Terminal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\streamlit_app\app.py
```

Die Benutzeroberfläche ist anschließend erreichbar unter:

`http://localhost:8501`

Im lokalen Betrieb kommuniziert Streamlit standardmäßig mit der API unter `http://localhost:8000`.

### 5.8 Batch-Analyse und Kundenpriorisierung

Über den Tab **Batch (CSV)** können mehrere Kunden gleichzeitig analysiert werden.

Der Ablauf umfasst:

1. Eine CSV-Datei mit den erforderlichen Kundendaten importieren.
2. Die Eingabedaten validieren und die drei Modellprognosen über die API abrufen.
3. Für jeden Kunden die prognostizierte Kampagnenannahmewahrscheinlichkeit anzeigen.
4. Die Kunden nach ihrer Wahrscheinlichkeit absteigend sortieren.
5. Einen eindeutigen Prioritätsrang (`Prioritaetsrang`) vergeben.
6. Die Ergebnisse einschließlich Prioritätsrang als CSV-Datei herunterladen.

Die Kampagnenannahmewahrscheinlichkeit dient zur Priorisierung der Kundenkontakte. Ein höherer Wert bedeutet eine höhere modellbasierte Priorität, garantiert jedoch keine tatsächliche Kampagnenannahme.

## 6. Interaktive API-Dokumentation

FastAPI stellt eine interaktive Dokumentation zur Verfügung.

| Adresse | Funktion |
|---|---|
| http://127.0.0.1:8000/docs | Swagger UI |
| http://127.0.0.1:8000/health | API- und Modellstatus |
| http://127.0.0.1:8000/metrics | Modellkennzahlen |
| http://127.0.0.1:8000/cluster/stats | Zusätzliche statistische Clusteranalysen |
| http://127.0.0.1:8000/feature-importance | Aggregierte Feature Importances der 17 ursprünglichen Eingangsmerkmale |
| http://127.0.0.1:8000/gains | Kumulative Gains-Kurve und Lift-Analyse |

Über Swagger UI können die Endpunkte direkt getestet werden. Die Eingabedaten werden als JSON übermittelt.

## 7. Datenverarbeitung und Modellarchitektur

### 7.1 Feature Engineering

Die Datei `app/features.py` definiert die für die Vorhersagen verwendeten Eingabevariablen und die Zuordnung der Dataset-Spalten.

Die Datei `train.py` übernimmt:

- Laden des Datensatzes
- Datenbereinigung und Vorverarbeitung
- Training der Machine-Learning-Modelle
- Evaluation der Modelle
- Speicherung der trainierten Modelle und Kennzahlen

Die Ausgabespalten des Datensatzes werden zur Berechnung der Zielvariable `total_spending` verwendet und nicht als Eingabevariablen für die Vorhersage genutzt.

Das Alter wird anhand des Geburtsjahres mit dem Referenzjahr 2014 berechnet.

### 7.2 Modellkennzahlen

Die Leistungskennzahlen werden in `models/metrics.json` gespeichert und über den Endpunkt `/metrics` bereitgestellt.

Die wichtigsten Kennzahlen sind:

- **Klassifikation:** Accuracy, Precision, Recall, F1-Score und ROC-AUC
- **Clustering:** Anzahl der Cluster und Silhouette Score
- **Regression:** R², MAE und RMSE

### 7.3 Ergebnisse der Modellbewertung

Die folgenden Ergebnisse stammen aus der aktuellen Modellevaluation. Die Kennzahlen werden in `models/metrics.json` gespeichert.

**Klassifikation – Kampagnenvorhersage:**

Das RandomForestClassifier-Modell wurde mit `GroupShuffleSplit` evaluiert. Die Aufteilung erfolgte im Verhältnis 80 % Trainingsdaten und 20 % Testdaten (1.792 Trainingsdatensätze und 448 Testdatensätze).

Die Gruppierung erfolgt anhand identischer Kundenprofile auf Basis der verwendeten Modellvariablen. Profile mit identischen Merkmalswerten werden derselben Gruppe zugeordnet und bleiben entweder vollständig im Trainings- oder im Testdatensatz. Dadurch wird verhindert, dass identische Profile in beiden Datensätzen vorkommen.

| Kennzahl | Ergebnis |
|---|---:|
| Accuracy | 0,8192 |
| Precision | 0,3846 |
| Recall | 0,7018 |
| F1-Score | 0,4969 |
| ROC-AUC | 0,8816 |

**Clustering – Kundensegmentierung:**

Das KMeans-Modell segmentiert 2.240 Kunden in zwei Cluster. Für das Clustering wurden 12 Eingabevariablen verwendet.

| Kennzahl | Ergebnis |
|---|---:|
| Anzahl Kunden | 2.240 |
| Anzahl Cluster | 2 |
| Silhouette Score | 0,2289 |

Der Silhouette Score wurde auf dem verwendeten Datensatz berechnet und stellt keine externe Validierung mit neuen Kundendaten dar.

**Regression – Ausgabenprognose:**

Das RandomForestRegressor-Modell wurde ebenfalls mit `GroupShuffleSplit` evaluiert (80 % Trainingsdaten und 20 % Testdaten).

| Kennzahl | Ergebnis |
|---|---:|
| R² | 0,7509 |
| MAE | 203,80 |
| RMSE | 292,18 |

### 7.4 Zusätzliche statistische Clusteranalyse

Zusätzlich zur KMeans-Segmentierung wurden statistische Analysen durchgeführt, um die Unterschiede zwischen den beiden Kundensegmenten genauer zu untersuchen.

Die Ergebnisse werden in `models/cluster_stats.json` gespeichert und über den GET-Endpunkt `/cluster/stats` bereitgestellt.

**Datengrundlage:**

- 2.240 Kunden
- 2 Kundensegmente
- 12 Eingabevariablen für das Clustering

**Clusterprofile:**

| Kennzahl | Cluster 0 | Cluster 1 |
|---|---:|---:|
| Anzahl Kunden | 1.110 | 1.130 |
| Durchschnittsalter | 46,86 | 41,43 |
| Durchschnittliches Einkommen | 68.710,88 | 35.454,06 |
| Durchschnittliche Gesamtausgaben | 1.075,50 | 144,41 |
| Webkäufe | 5,64 | 2,56 |
| Katalogkäufe | 4,68 | 0,68 |
| Filialkäufe | 8,15 | 3,47 |
| Website-Besuche pro Monat | 3,94 | 6,67 |

Die Ergebnisse zeigen unterschiedliche Kunden- und Kaufprofile. Cluster 0 weist höhere durchschnittliche Einkommen und Gesamtausgaben sowie mehr Käufe über die verschiedenen Vertriebskanäle auf. Cluster 1 besucht die Website häufiger, weist jedoch geringere durchschnittliche Ausgaben auf.

**Statistische Untersuchung der Kampagnenakzeptanz:**

Zur Untersuchung der Unterschiede zwischen den Clustern wurden zweiseitige Fisher-Exakt-Tests durchgeführt. Für die sechs Kampagnenvariablen wurde eine Bonferroni-Korrektur angewendet.

| Kampagne | Akzeptanz Cluster 0 | Akzeptanz Cluster 1 | Signifikant nach Bonferroni |
|---|---:|---:|---|
| Kampagne 1 | 12,34 % | 0,62 % | Ja |
| Kampagne 2 | 2,52 % | 0,18 % | Ja |
| Kampagne 3 | 7,21 % | 7,35 % | Nein |
| Kampagne 4 | 13,15 % | 1,86 % | Ja |
| Kampagne 5 | 14,68 % | 0,00 % | Ja |
| Letzte Kampagne | 19,37 % | 10,53 % | Ja |

Bei einem Signifikanzniveau von 5 % liegt die Bonferroni-korrigierte Schwelle bei 0,00833.

Für fünf der sechs untersuchten Kampagnen wurden statistisch signifikante Unterschiede festgestellt. Für Kampagne 3 wurde kein signifikanter Unterschied festgestellt.

**Bootstrap-Stabilitätsanalyse:**

Die Stabilität des Clusterings wurde mit 30 Bootstrap-Wiederholungen untersucht. Als Vergleichsmetrik wurde der Adjusted Rand Index (ARI) verwendet.

| Kennzahl | Ergebnis |
|---|---:|
| Anzahl Wiederholungen | 30 |
| Durchschnittlicher ARI | 0,9300 |
| Median des ARI | 0,9290 |
| Minimaler ARI | 0,8688 |
| Maximaler ARI | 0,9929 |
| Standardabweichung | 0,0305 |

Die Ergebnisse deuten auf eine hohe Reproduzierbarkeit der Clusterzuordnung bei wiederholter Stichprobenziehung aus demselben Datensatz hin.

**Interpretationshinweise:**

- Statistische Zusammenhänge zeigen keine kausalen Wirkungen.
- Kampagne 3 weist nach der Bonferroni-Korrektur keinen statistisch signifikanten Unterschied zwischen den Clustern auf.
- Kampagne 5 sollte vorsichtig interpretiert werden, da Cluster 1 keine Kampagnenannahme aufweist.
- Die Bootstrap-Analyse bewertet die Stabilität innerhalb des verwendeten Datensatzes und stellt keine externe Validierung mit neuen Kundendaten dar.

## 8. MySQL-Datenbank

Für die Speicherung der Daten wird MySQL verwendet.

Die Datenbankverbindung erfolgt über SQLAlchemy und PyMySQL.

### 8.1 Datenbankstruktur

Es werden zwei Datenbanken verwendet:

| Datenbank | Verwendung |
|---|---|
| `marktkampagne_db` | Hauptdatenbank für die Anwendung |
| `marktkampagne_test_db` | Separate Testdatenbank für automatisierte Tests |

Die Datenbanken enthalten folgende Tabellen:

| Tabelle | Beschreibung |
|---|---|
| `customers` | Speicherung der Kundendaten |
| `predictions` | Speicherung der berechneten Vorhersagen |

Die Tabelle `predictions` enthält unter anderem folgende Spalten:

- `id`: Eindeutige ID der gespeicherten Vorhersage.
- `customer_id`: Zugehörige Kunden-ID (Fremdschlüssel zu `customers.customer_id`).
- `model_type`: Art des verwendeten Modells.
- `result`: Vorhersageergebnis im JSON-Format.
- `created_at`: Zeitpunkt der Speicherung.

#### Datenbank initialisieren und Kundendaten importieren

Nach der Konfiguration der MySQL-Verbindung können die Datenbanktabellen erstellt und die Kundendaten importiert werden.

**1. Datenbanktabellen erstellen**

```powershell
.\.venv\Scripts\python.exe create_tables.py
```

**2. Kundendaten importieren**

Die Datei `Marktkampagne.csv` muss zuvor im Verzeichnis `data/` abgelegt werden.

```powershell
.\.venv\Scripts\python.exe import_customers.py
```

**Wichtiger Hinweis:** Beim Import werden zunächst alle vorhandenen Datensätze der Tabelle `customers` gelöscht und anschließend durch die Kundendaten aus der CSV-Datei ersetzt.

### 8.2 Speicherung der Vorhersagen

Nach einer erfolgreichen Vorhersage werden die Ergebnisse in der Tabelle `predictions` gespeichert.

Die drei Modelltypen sind:

| Modelltyp | Ergebnis |
|---|---|
| `campaign` | Kampagnenannahme und Wahrscheinlichkeit |
| `cluster` | Zugehöriges Kundensegment |
| `spending` | Geschätzte Gesamtausgaben |

**Beispiel eines gespeicherten Ergebnisses:**

```json
{
    "model": "RandomForestClassifier",
    "probability": 0.0818,
    "accepts_campaign": false
}
```

Die gespeicherten Ergebnisse können über die GET-Endpunkte `/predictions` und `/predictions/{prediction_id}` abgerufen werden.

### 8.3 Trennung von Produktions- und Testdatenbank

Für die Anwendung und die automatisierten Tests werden getrennte Datenbanken verwendet:

- `marktkampagne_db`: Hauptdatenbank mit den Kundendaten und den gespeicherten Vorhersagen.
- `marktkampagne_test_db`: Separate Testdatenbank für automatisierte Tests.

Dadurch bleiben die ursprünglichen Kundendaten während der Tests geschützt.

Die Testdatenbank kann nach einem Testlauf leer sein, wenn die Testdaten während der Tests wieder bereinigt werden. Das ist kein Fehler.

### 8.4 Datenbankverbindung im lokalen Betrieb und mit Docker

Die Datenbankverbindung wird über Umgebungsvariablen konfiguriert.

**Lokaler Betrieb:**

```text
DB_HOST=localhost
DB_PORT=3306
DB_NAME=marktkampagne_db
```

**Docker-Betrieb:**

```text
DB_HOST=host.docker.internal
DB_PORT=3306
DB_NAME=marktkampagne_db
```

`host.docker.internal` ermöglicht dem Docker-Container, den MySQL-Server auf dem Windows-Host zu erreichen.

Die übrigen Zugangsdaten (`DB_USER` und `DB_PASSWORD`) müssen ebenfalls korrekt gesetzt sein.

### 8.5 Datenbankkontrolle

Die MySQL-Datenbank kann mit MySQL Workbench kontrolliert werden. Dazu gehören die Überprüfung der Kundendaten, der gespeicherten Vorhersagen und der Testdatenbank.

Die entsprechenden SQL-Abfragen zur Datenbankkontrolle sind in der [Betriebsdokumentation](docs/BETRIEB.md#datenbankkontrolle-mit-mysql-workbench) zusammengefasst.

Die Testdatenbank enthält die Tabellen `customers` und `predictions`. Die Testdaten werden im Rahmen der automatisierten Tests bereinigt.

### 8.6 Nachweis der Datenbankspeicherung

Bei der Kontrolle am 08.12.2026 wurde die Speicherung der Vorhersagen in der Hauptdatenbank überprüft.

Die letzten drei überprüften Einträge gehörten zum Kunden mit der ID `5524`:

| ID | Modelltyp | Ergebnis |
|---:|---|---|
| 191 | campaign | Wahrscheinlichkeit 0,0818; Kampagne nicht angenommen |
| 192 | cluster | Cluster 1 |
| 193 | spending | Geschätzte Ausgaben: 274,71 |

Damit wurde die Speicherung der Ergebnisse aus Klassifikation, Clustering und Regression in MySQL überprüft.

*Hinweis: Die IDs und die Anzahl der gespeicherten Vorhersagen sind zeitabhängige Kontrollwerte und können sich durch weitere API-Aufrufe ändern.*

## 9. Automatisierte Tests

Die API wurde mit **Pytest** getestet.

Die Tests überprüfen unter anderem:

- Verfügbarkeit der API
- Funktion der drei Machine-Learning-Modelle
- Einzel- und Batch-Vorhersagen
- Eingabevalidierung
- Abruf gespeicherter Vorhersagen
- Abruf der Modellkennzahlen
- Fehlerbehandlung bei fehlenden Modellen
- Datenbankverbindung und Datenbanksitzungen
- Fehlerbehandlung beim Speichern von Vorhersagen
- Verhalten bei fehlendem Datenbankpasswort

### 9.1 Testdatenbank konfigurieren

Für die automatisierten Tests wird ausschließlich die Datenbank `marktkampagne_test_db` verwendet.

Die Testkonfiguration benötigt folgende Umgebungsvariablen:

| Variable | Beschreibung | Beispiel |
|---|---|---|
| `TEST_DB_USER` | MySQL-Testbenutzer | `marktkampagne_test` |
| `TEST_DB_PASSWORD` | Passwort des Testbenutzers | Eigenes Passwort |
| `TEST_DB_HOST` | MySQL-Serveradresse | `localhost` |
| `TEST_DB_PORT` | MySQL-Port | `3306` |
| `TEST_DB_NAME` | Name der Testdatenbank | `marktkampagne_test_db` |

**Beispiel für PowerShell unter Windows:**

```powershell
$env:TEST_DB_USER = "marktkampagne_test"
$env:TEST_DB_HOST = "localhost"
$env:TEST_DB_PORT = "3306"
$env:TEST_DB_NAME = "marktkampagne_test_db"

$securePassword = Read-Host "Passwort der Testdatenbank" -AsSecureString
$env:TEST_DB_PASSWORD = [System.Net.NetworkCredential]::new("", $securePassword).Password
```

Der Testbenutzer sollte nur die erforderlichen Berechtigungen auf `marktkampagne_test_db` besitzen.

**Wichtig:** `TEST_DB_NAME` muss exakt `marktkampagne_test_db` lauten. Die Testkonfiguration verhindert damit, dass Pytest versehentlich auf der Hauptdatenbank ausgeführt wird.

### 9.2 Tests ausführen

Alle automatisierten Tests starten:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 9.3 Testergebnisse

**Letzter erfolgreicher Testlauf am 15.12.2026:**

| Kennzahl | Ergebnis |
|---|---:|
| Erfolgreiche Tests | 27 |
| Fehlgeschlagene Tests | 0 |
| Warnungen | 1 |

Alle 27 automatisierten Tests wurden erfolgreich ausgeführt.

Die Tests überprüfen unter anderem die API-Endpunkte, die Machine-Learning-Modelle, die Datenbankfunktionen sowie die Fehlerbehandlung.

Zusätzlich wurden drei Tests für den neuen Endpunkt `/cluster/stats` integriert:

- Erfolgreicher Abruf der statistischen Analysen (HTTP 200).
- Fehlerbehandlung bei fehlender JSON-Datei (HTTP 404).
- Fehlerbehandlung bei ungültigem JSON-Inhalt (HTTP 500).

Die angezeigte Deprecation-Warnung betrifft die Verwendung von `httpx` mit `starlette.testclient`. Sie führte nicht zu fehlgeschlagenen Tests.

Die Tests verwenden die separate MySQL-Testdatenbank `marktkampagne_test_db`. Die Testdaten werden im Rahmen der Tests bereinigt.

Die Hauptdatenbank `marktkampagne_db` mit den Kundendaten blieb dabei erhalten.

## 10. Docker: Containerisierung und Bereitstellung

Die Marktkampagne-Anwendung besteht aus zwei Docker-Services:

- **API:** FastAPI mit den drei Machine-Learning-Modellen und MySQL-Anbindung.
- **Benutzeroberfläche:** Streamlit für Prognosen, Batch-Analysen und Ergebnisvisualisierungen.

Beide Services werden über Docker Compose verwaltet. Die MySQL-Datenbank läuft auf dem Windows-Host und wird über `host.docker.internal` angesprochen.

### 10.1 Docker-Architektur

| Komponente | Konfiguration |
|---|---|
| Compose-Service | `api` |
| API-Image | `marktkampagne-api:latest` |
| API-Port | `8000` |
| Compose-Service | `streamlit` |
| Streamlit-Image | `marktkampagne-streamlit:latest` |
| Streamlit-Port | `8501` |
| API-Arbeitsverzeichnis | `/srv` |
| Python-Version in den Containern | `3.12` |
| Datenbank | MySQL auf dem Windows-Host |
| Datenbankverbindung | `host.docker.internal` |

Die Streamlit-Oberfläche kommuniziert innerhalb des Docker-Compose-Netzwerks mit der API über `http://api:8000`.

Der Streamlit-Service wartet mit `depends_on` auf den erfolgreichen Health-Check der API.

### 10.2 Umgebungsvariablen konfigurieren

Im Projektverzeichnis muss eine Datei `.env` vorhanden sein.

Falls noch keine `.env` existiert, kann sie aus der Beispielkonfiguration erstellt werden:

```powershell
Copy-Item .env.example .env
```

Anschließend die Datei `.env` öffnen und die Datenbankverbindung konfigurieren:

| Variable | Beschreibung |
|---|---|
| `DB_USER` | MySQL-Benutzer mit Zugriff auf die Hauptdatenbank |
| `DB_PASSWORD` | Passwort dieses MySQL-Benutzers |
| `DB_NAME` | Name der Hauptdatenbank: `marktkampagne_db` |
| `DB_PORT` | MySQL-Port, normalerweise `3306` |

**Wichtig:**

- Das Passwort muss in `.env` eingetragen werden.
- Die Datei `.env` darf nicht in Git eingecheckt oder veröffentlicht werden.
- `.env.example` darf ausschließlich Beispielwerte bzw. Platzhalter enthalten.
- Der konfigurierte MySQL-Benutzer benötigt die erforderlichen Berechtigungen auf `marktkampagne_db`.
- Die Compose-Konfiguration verwendet `host.docker.internal`, um den MySQL-Server auf Windows zu erreichen.

### 10.3 Docker-Images erstellen und Services starten

Im Projektverzeichnis ausführen:

```powershell
docker compose up -d --build
```

Docker Compose erstellt bei Bedarf beide Images und startet anschließend die Services.

Die Option `-d` startet die Container im Hintergrund.

**Status der Services anzeigen:**

```powershell
docker compose ps
```

Erwartete Services:

- `api`
- `streamlit`

Der API-Service sollte den Status `healthy` erreichen. Anschließend kann Streamlit starten.

**Images anzeigen:**

```powershell
docker images
```

### 10.4 Docker-Betrieb und Kontrolle

Die Anwendung kann gemeinsam mit Docker Compose gestartet und verwaltet werden. Dazu gehören die Kontrolle der Container, die Überprüfung der API und der Streamlit-Oberfläche sowie die Anzeige der Logs.

Die detaillierten Docker-Befehle für Start, Stopp, Neustart, Fehleranalyse und den alternativen Einzelstart der API sind in der [Betriebsdokumentation](docs/BETRIEB.md#docker-betrieb) beschrieben.

**Erreichbare Anwendungen:**

| Adresse | Funktion |
|---|---|
| http://127.0.0.1:8000/docs | Interaktive Swagger-Dokumentation |
| http://127.0.0.1:8000/health | API- und Modellstatus |
| http://127.0.0.1:8000/metrics | Modellkennzahlen |
| http://127.0.0.1:8000/cluster/stats | Statistische Clusteranalysen |
| http://127.0.0.1:8000/feature-importance | Feature Importance |
| http://127.0.0.1:8000/gains | Kumulative Gains-Kurve und Lift-Analyse |
| http://127.0.0.1:8501 | Streamlit-Benutzeroberfläche |

Die entsprechenden SQL-Abfragen zur Datenbankkontrolle sind in der [Betriebsdokumentation](docs/BETRIEB.md#datenbankkontrolle-mit-mysql-workbench) zusammengefasst.

## 11. Projektstatus, Ergebnisse und geschäftlicher Mehrwert

Die Marktkampagne-Anwendung wurde entwickelt, getestet und mit Docker Compose containerisiert. Sie verbindet drei Machine-Learning-Modelle mit einer FastAPI-REST-Schnittstelle, einer interaktiven Streamlit-Oberfläche und einer MySQL-Datenbank.

### 11.1 Geschäftliche Erkenntnisse – Kundencluster

Die K-Means-Analyse segmentiert 2.240 Kunden anhand von 12 demografischen und verhaltensbezogenen Merkmalen in zwei Cluster.

| Kennzahl | Cluster 0 – Hoher Kundenwert | Cluster 1 – Digitales Potenzial |
|---|---:|---:|
| Kundenanzahl | 1.110 | 1.130 |
| Durchschnittsalter | 46,86 Jahre | 41,43 Jahre |
| Durchschnittliches Einkommen | 68.710,88 | 35.454,06 |
| Durchschnittliche Gesamtausgaben | 1.075,50 | 144,41 |
| Webbesuche pro Monat | 3,94 | 6,67 |
| Katalogkäufe | 4,68 | 0,68 |
| Ladenkäufe | 8,15 | 3,47 |

**Handlungsempfehlungen:**

- **Cluster 0:** Kundenbindung durch gezielte Angebote über Katalog- und Filialkanäle testen; dabei Kontaktkosten und das Risiko unnötiger Ansprache bereits aktiver Kunden berücksichtigen.
- **Cluster 1:** Digitale Angebote zur Verbesserung der Kaufkonversion testen; dabei die hohen Webbesuche bei gleichzeitig niedrigen Ausgaben und das Risiko ausbleibender Käufe beobachten.

Die Cluster beschreiben unterschiedliche Kundenprofile. Sie stellen keine kausalen Erklärungen für das Kaufverhalten dar.

### 11.2 Feature Importance – wichtigste Modellmerkmale

Die Feature Importance des Random-Forest-Klassifikationsmodells bewertet die relative Bedeutung der 17 Eingangsvariablen für die Vorhersage der Kampagnenannahme.

Die fünf wichtigsten Variablen sind:

| Rang | Variable | Relative Wichtigkeit |
|---:|---|---:|
| 1 | Recency | 15,04 % |
| 2 | Income | 11,29 % |
| 3 | Num_Catalog | 8,88 % |
| 4 | Num_Web | 7,98 % |
| 5 | Kampagne_5_Akzeptiert | 7,79 % |

Die fünf Kampagnenvariablen gehören zu den zusätzlichen Eingangsmerkmalen des Klassifikationsmodells. Sie beschreiben frühere Kampagnenannahmen und werden nicht für das Clustering oder die Ausgabenregression verwendet.

Die Werte basieren auf aggregierten Feature-Importances des Random-Forest-Modells. Sie zeigen relative Modellbeiträge, aber weder die Richtung eines Zusammenhangs noch einen kausalen Einfluss.

### 11.3 Kampagnen-Ranking – Gains und Lift

Für die Bewertung des Kunden-Rankings wurden die vorhergesagten Annahmewahrscheinlichkeiten auf dem separaten Testdatensatz absteigend sortiert.

**Ergebnis:** Durch die gezielte Ansprache der 20 % am höchsten bewerteten Kunden werden 68,42 % der tatsächlichen Kampagnenannahmen im Testdatensatz erfasst.

| Zielgruppe | Kunden im Test | Erfasste Annahmen | Anteil erfasster Annahmen | Lift |
|---|---:|---:|---:|---:|
| Top 10 % | 45 | 33 | 57,89 % | 5,76 |
| Top 20 % | 90 | 39 | 68,42 % | 3,41 |
| Top 30 % | 135 | 47 | 82,46 % | 2,74 |
| Top 50 % | 224 | 53 | 92,98 % | 1,86 |

Der Testdatensatz umfasst 448 Kunden mit 57 tatsächlichen Kampagnenannahmen. Die Basisrate beträgt 12,72 %. Der Lift vergleicht die Annahmequote der ausgewählten Kundengruppe mit dieser Basisrate.

Das Ranking dient der Priorisierung von Kundenkontakten. Eine hohe vorhergesagte Wahrscheinlichkeit ist keine Garantie für eine tatsächliche Annahme.

### 11.4 Modellbewertung

**Klassifikation – RandomForestClassifier**

- Accuracy: 81,92 %
- Precision: 38,46 %
- Recall: 70,18 %
- F1-Score: 49,69 %
- ROC-AUC: 88,16 %

**Clustering – K-Means**

- Kunden: 2.240
- Cluster: 2
- Silhouette Score: 0,2289

**Regression – RandomForestRegressor**

- R²: 0,7509
- MAE: 203,80
- RMSE: 292,18

Die Klassifikation und Regression wurden mit einem gruppenbasierten Train-Test-Split (GroupShuffleSplit, 80/20) bewertet. Das Clustering wurde auf dem vollständigen Datensatz mit 2.240 Kunden durchgeführt und bewertet.

### 11.5 Grenzen der Analyse

- Die Analyse basiert auf einem Datensatz mit 2.240 Kunden. Die Übertragbarkeit auf andere Kundengruppen ist nicht automatisch gewährleistet.
- Die zeitliche Aktualität der Kundendaten muss vor einem produktiven Kampagneneinsatz geprüft werden.
- Cluster und Feature Importance zeigen Muster und statistische Zusammenhänge, aber keine Kausalität.
- Die Gains- und Lift-Werte stammen aus einem historischen Testdatensatz mit 448 Kunden. Zukünftige Kampagnen können andere Ergebnisse liefern.
- Die Clusterstabilität wurde durch Bootstrap-Resampling innerhalb desselben Datensatzes untersucht. Dies ersetzt keine externe Validierung.

### 11.6 Technischer Status und Tests

Folgende Funktionen wurden überprüft:

- REST-API mit FastAPI
- Interaktive Streamlit-Benutzeroberfläche
- Drei integrierte Machine-Learning-Modelle
- Individuelle Kundenprognosen
- Batch-Prognosen mit CSV-Import
- Speicherung und Abruf der Vorhersagen über MySQL
- Kundenclusteranalyse mit statistischer Auswertung
- Geschäftliche Erkenntnisse und Handlungsempfehlungen
- Feature Importance mit 17 Eingangsvariablen
- Modellbewertung und Gains-/Lift-Auswertung
- Automatisierte API-Tests mit Pytest
- Docker-Compose-Betrieb mit API und Streamlit

**Testergebnis (15.12.2026):** 27 erfolgreiche Tests, 0 fehlgeschlagene Tests, 3 Warnungen.

**Docker-Status:** Beide Services (API und Streamlit) wurden erfolgreich gebaut und gestartet. Die API wurde über den Health-Endpunkt überprüft.

Das Projekt demonstriert praktische Kenntnisse in Data Science, Machine Learning, Kundenanalyse, statistischer Auswertung, REST-API-Entwicklung, relationalen Datenbanken und Containerisierung.

## Autor

**Mamadou Dian Diallo**

Angehender Data Scientist | Data Science & Data Engineering

- **GitHub:** [Dian026](https://github.com/Dian026)
- **LinkedIn:** [Profil LinkedIn](https://www.linkedin.com/in/dian-diallo-data)
