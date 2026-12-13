# Betriebsdokumentation – Marktkampagne

## Datenbankkontrolle mit MySQL Workbench

Die folgenden SQL-Abfragen ermöglichen die Kontrolle der Hauptdatenbank und der Testdatenbank.

### 1. Hauptdatenbank auswählen und Kundenzahl prüfen

```sql
USE marktkampagne_db;

SELECT COUNT(*) AS Anzahl_Kunden
FROM customers;
```

### 2. Anzahl der gespeicherten Vorhersagen prüfen

```sql
SELECT COUNT(*) AS Anzahl_Vorhersagen
FROM predictions;
```

### 3. Letzte gespeicherte Vorhersagen anzeigen

```sql
SELECT *
FROM predictions
ORDER BY id DESC
LIMIT 10;
```

### 4. Vorhersagen nach Modelltyp gruppieren

```sql
SELECT
    model_type,
    COUNT(*) AS Anzahl_Vorhersagen
FROM predictions
GROUP BY model_type;
```

### 5. Testdatenbank kontrollieren

```sql
USE marktkampagne_test_db;

SELECT COUNT(*) AS Anzahl_Testkunden
FROM customers;

SELECT COUNT(*) AS Anzahl_Testvorhersagen
FROM predictions;
```

Die Testdatenbank enthält die Tabellen `customers` und `predictions`. Die Testdaten werden im Rahmen der automatisierten Tests bereinigt.

**Hinweis:** Vor der Ausführung von SQL-Abfragen immer prüfen, ob die richtige Datenbank ausgewählt ist. Änderungen an der Hauptdatenbank können produktive Daten betreffen.

## Docker-Betrieb

Diese Anleitung beschreibt die Verwaltung und Kontrolle der Anwendung mit Docker Compose sowie den alternativen Einzelstart der API.

### 1. Container und Logs kontrollieren

**Status der Compose-Services:**

```powershell
docker compose ps
```

**Logs beider Services anzeigen:**

```powershell
docker compose logs --tail 50
```

**Nur API-Logs:**

```powershell
docker compose logs --tail 50 api
```

**Nur Streamlit-Logs:**

```powershell
docker compose logs --tail 50 streamlit
```

**Logs kontinuierlich verfolgen:**

```powershell
docker compose logs -f
```

Mit `Strg + C` wird die Log-Anzeige beendet. Die Container laufen dabei weiter.

### 2. API und Streamlit im Docker-Betrieb testen

Nach erfolgreichem Start sind beide Anwendungen über folgende Adressen erreichbar:

| Adresse | Funktion |
|---|---|
| http://127.0.0.1:8000/docs | Interaktive Swagger-Dokumentation |
| http://127.0.0.1:8000/health | API- und Modellstatus |
| http://127.0.0.1:8000/metrics | Modellkennzahlen |
| http://127.0.0.1:8000/cluster/stats | Statistische Clusteranalysen |
| http://127.0.0.1:8000/feature-importance | Feature Importance |
| http://127.0.0.1:8000/gains | Kumulative Gains-Kurve und Lift-Analyse |
| http://127.0.0.1:8501 | Streamlit-Benutzeroberfläche |

**Health-Check über PowerShell:**

```powershell
Invoke-RestMethod http://localhost:8000/health
```

**Modellkennzahlen abrufen:**

```powershell
Invoke-RestMethod http://localhost:8000/metrics
```

### 3. Services stoppen und neu starten

**Beide Services stoppen und Container entfernen:**

```powershell
docker compose down
```

Die Images und persistenten Projektdateien werden dadurch nicht gelöscht.

**Services erneut starten:**

```powershell
docker compose up -d
```

**Services erneut bauen und starten, beispielsweise nach einer Codeänderung:**

```powershell
docker compose up -d --build
```

**Nur einen Service neu starten:**

```powershell
docker compose restart api
```

oder:

```powershell
docker compose restart streamlit
```

### 4. Lokaler Betrieb und Docker-Betrieb

Die Anwendung kann lokal mit Python oder gemeinsam über Docker Compose ausgeführt werden.

| Merkmal | Lokaler Betrieb | Docker Compose |
|---|---|---|
| API | FastAPI / Uvicorn | Container `api` |
| Benutzeroberfläche | Streamlit | Container `streamlit` |
| Python-Version | Lokale virtuelle Umgebung | 3.12 |
| API-Port | `8000` | `8000` |
| Streamlit-Port | `8501` | `8501` |
| API-Adresse | `http://localhost:8000` | `http://localhost:8000` |
| Streamlit-Adresse | `http://localhost:8501` | `http://localhost:8501` |
| Datenbankhost | `localhost` | `host.docker.internal` |

Beide Betriebsarten verwenden dieselben trainierten Machine-Learning-Modelle und die konfigurierte Hauptdatenbank.

**Wichtig:** Die API und Streamlit können nicht gleichzeitig denselben Host-Port belegen. Bei parallelem lokalem und Docker-Betrieb müssen gegebenenfalls andere Host-Ports verwendet werden.

### 5. Alternative: API einzeln mit Docker starten

Unabhängig von Docker Compose kann die API auch separat gebaut und gestartet werden.

**Docker-Image erstellen:**

```powershell
docker build -t marktkampagne-api .
```

**Datenbankvariablen setzen:**

```powershell
$env:DB_USER = "DEIN_MYSQL_BENUTZER"
$env:DB_HOST = "host.docker.internal"
$env:DB_PORT = "3306"
$env:DB_NAME = "marktkampagne_db"

$securePassword = Read-Host "MySQL-Passwort" -AsSecureString
$env:DB_PASSWORD = [System.Net.NetworkCredential]::new("", $securePassword).Password
```

**API-Container erstellen und starten:**

```powershell
docker run -d `
  --name marktkampagne-container `
  -p 8000:8000 `
  -e DB_USER=$env:DB_USER `
  -e DB_PASSWORD=$env:DB_PASSWORD `
  -e DB_HOST=$env:DB_HOST `
  -e DB_PORT=$env:DB_PORT `
  -e DB_NAME=$env:DB_NAME `
  marktkampagne-api
```

**Container kontrollieren:**

```powershell
docker ps -a
```

**Logs anzeigen:**

```powershell
docker logs --tail 20 marktkampagne-container
```

**Container stoppen:**

```powershell
docker stop marktkampagne-container
```

**Container erneut starten:**

```powershell
docker start marktkampagne-container
```

**Container entfernen, wenn er nicht mehr benötigt wird:**

```powershell
docker rm marktkampagne-container
```

Diese Einzelinstallation startet ausschließlich die API. Für den gemeinsamen Betrieb der API und der Streamlit-Oberfläche wird Docker Compose empfohlen.
