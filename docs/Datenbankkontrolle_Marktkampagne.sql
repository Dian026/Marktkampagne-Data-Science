
/*
===============================================================================
PROJEKT:       MARKTKAMPAGNE – MACHINE LEARNING API
DATEI:         01_Datenbankkontrolle_Marktkampagne.sql
BEREICH:       Datenbankverwaltung und Qualitätskontrolle
DATUM:         08.12.2026

ZIEL
----
Dieses Skript dokumentiert die MySQL-Datenbanken des Projekts und überprüft
die Datenintegrität sowie die Speicherung von Machine-Learning-Vorhersagen.

Es dient als technischer Nachweis für die Integration von MySQL, SQLAlchemy,
FastAPI und Docker.

INHALT
------
1. Hauptdatenbank überprüfen
2. Kundendaten analysieren
3. Vorhersagen und Tabellenstruktur überprüfen
4. Ergebnisse der Machine-Learning-Modelle analysieren
5. Speicherung von API-Ergebnissen kontrollieren
6. Separate Testdatenbank überprüfen
7. Docker-Betrieb dokumentieren

SICHERHEIT
----------
- Dieses Skript enthält ausschließlich Kontroll- und Leseabfragen.
- Es werden keine Tabellen oder Datensätze verändert oder gelöscht.
- Passwörter und Zugangsdaten werden bewusst nicht dokumentiert.
- Die Testdatenbank ist von der Hauptdatenbank getrennt.
- Zugangsdaten werden ausschließlich über Umgebungsvariablen bereitgestellt.

VORAUSSETZUNGEN
---------------
- MySQL Server
- MySQL Workbench oder MySQL CLI
- Hauptdatenbank: marktkampagne_db
- Testdatenbank: marktkampagne_test_db

===============================================================================
*/


/*
===============================================================================
1. HAUPTDATENBANK ÜBERPRÜFEN
===============================================================================
*/

USE marktkampagne_db;

-- 1.1 Aktuelle Datenbankverbindung überprüfen
SELECT
    DATABASE() AS Aktuelle_Datenbank,
    @@hostname AS MySQL_Server,
    @@port AS MySQL_Port,
    VERSION() AS MySQL_Version;

-- 1.2 Vorhandene Tabellen anzeigen
SHOW TABLES;


/*
===============================================================================
2. KUNDENDATEN ANALYSIEREN
===============================================================================
*/

-- 2.1 Gesamtzahl der gespeicherten Kunden ermitteln
SELECT
    COUNT(*) AS Anzahl_Kunden
FROM customers;

-- 2.2 Kunden-ID-Bereich überprüfen
SELECT
    MIN(customer_id) AS Kleinste_Kunden_ID,
    MAX(customer_id) AS Groesste_Kunden_ID,
    COUNT(DISTINCT customer_id) AS Eindeutige_Kunden
FROM customers;

-- 2.3 Beispielhafte Kundendatensätze anzeigen
SELECT
    customer_id,
    income,
    birth_year,
    education,
    marital_status
FROM customers
ORDER BY customer_id
LIMIT 10;

-- 2.4 Verwendeten Beispielkunden überprüfen
SELECT
    customer_id,
    income,
    birth_year,
    education,
    marital_status
FROM customers
WHERE customer_id = 5524;


/*
===============================================================================
3. VORHERSAGEN: TABELLENSTRUKTUR UND DATEN
===============================================================================
*/

-- 3.1 Tabellenstruktur überprüfen
SHOW CREATE TABLE predictions;

-- 3.2 Gesamtzahl der gespeicherten Vorhersagen ermitteln
SELECT
    COUNT(*) AS Gesamtzahl_Vorhersagen
FROM predictions;

-- 3.3 Vorhersagen nach Modelltyp gruppieren
SELECT
    model_type AS Modelltyp,
    COUNT(*) AS Anzahl_Vorhersagen
FROM predictions
GROUP BY model_type
ORDER BY model_type;

-- 3.4 Die zuletzt gespeicherten Vorhersagen anzeigen
SELECT
    id,
    customer_id,
    model_type,
    result,
    created_at
FROM predictions
ORDER BY id DESC
LIMIT 10;

-- 3.5 Vorhersagen des Beispielkunden anzeigen
SELECT
    id,
    customer_id,
    model_type,
    result,
    created_at
FROM predictions
WHERE customer_id = 5524
ORDER BY id DESC
LIMIT 10;


/*
===============================================================================
4. MACHINE-LEARNING-MODELLE: ERGEBNISSE ANALYSIEREN
===============================================================================
*/

-- 4.1 Kampagnenklassifikation
SELECT
    id,
    customer_id,
    result,
    created_at
FROM predictions
WHERE model_type = 'campaign'
ORDER BY id DESC
LIMIT 10;

-- 4.2 Kundensegmentierung (Clustering)
SELECT
    id,
    customer_id,
    result,
    created_at
FROM predictions
WHERE model_type = 'cluster'
ORDER BY id DESC
LIMIT 10;

-- 4.3 Ausgabenprognose (Regression)
SELECT
    id,
    customer_id,
    result,
    created_at
FROM predictions
WHERE model_type = 'spending'
ORDER BY id DESC
LIMIT 10;


/*
===============================================================================
5. FASTAPI UND DOCKER: SPEICHERUNG DER API-ERGEBNISSE ÜBERPRÜFEN
===============================================================================

ZIEL
----
Nach API-Aufrufen wird überprüft, ob die erzeugten Vorhersagen erfolgreich
in der MySQL-Tabelle predictions gespeichert wurden.

VORGEHEN
--------
1. Docker-Container starten oder die API lokal ausführen.
2. Swagger-Dokumentation öffnen:
   http://127.0.0.1:8000/docs

3. Folgende API-Endpunkte testen:
   POST /predict/campaign
   POST /predict/cluster
   POST /predict/spending
   POST /predict/all
   POST /predict/batch

4. Anschließend die folgenden SQL-Abfragen ausführen.

===============================================================================
*/

-- 5.1 Aktive Datenbankverbindung überprüfen
SELECT
    DATABASE() AS Verwendete_Datenbank,
    @@hostname AS MySQL_Server,
    @@port AS MySQL_Port;

-- 5.2 Neueste API-Vorhersagen anzeigen
SELECT
    id,
    customer_id,
    model_type,
    result,
    created_at
FROM predictions
ORDER BY id DESC
LIMIT 15;

-- 5.3 Anzahl der Vorhersagen je Modelltyp überprüfen
SELECT
    model_type AS Modelltyp,
    COUNT(*) AS Anzahl_Vorhersagen
FROM predictions
GROUP BY model_type
ORDER BY model_type;

-- 5.4 API-Ergebnisse für den Beispielkunden überprüfen
SELECT
    id,
    customer_id,
    model_type,
    result,
    created_at
FROM predictions
WHERE customer_id = 5524
ORDER BY id DESC
LIMIT 10;


/*
===============================================================================
6. SEPARATE TESTDATENBANK ÜBERPRÜFEN
===============================================================================

ZIEL
----
Die Testdatenbank wird für automatisierte Tests mit Pytest verwendet.

Die Trennung von Haupt- und Testdatenbank verhindert, dass automatisierte
Tests versehentlich Daten der Hauptdatenbank verändern.

WICHTIG
-------
Die folgenden Abfragen dienen ausschließlich der Kontrolle.
Die Testdatenbank kann abhängig vom letzten Testlauf leer sein.

===============================================================================
*/

-- 6.1 Testdatenbank auswählen
USE marktkampagne_test_db;

-- 6.2 Aktive Testdatenbank und MySQL-Version überprüfen
SELECT
    DATABASE() AS Aktuelle_Testdatenbank,
    VERSION() AS MySQL_Version;

-- 6.3 Vorhandene Tabellen anzeigen
SHOW TABLES;

-- 6.4 Anzahl der Testkunden überprüfen
SELECT
    COUNT(*) AS Anzahl_Testkunden
FROM customers;

-- 6.5 Anzahl der Testvorhersagen überprüfen
SELECT
    COUNT(*) AS Anzahl_Testvorhersagen
FROM predictions;

-- 6.6 Beispielkunden überprüfen, sofern vorhanden
SELECT
    customer_id
FROM customers
WHERE customer_id = 5524;


/*
===============================================================================
7. DOCKER-BETRIEB UND API-KONTROLLE
===============================================================================

Die folgenden Befehle werden in PowerShell ausgeführt, nicht in MySQL
Workbench.

DOCKER-CONTAINER
----------------

Aktive Container anzeigen:
    docker ps

Alle Container anzeigen:
    docker ps -a

Container starten:
    docker start marktkampagne-container

Container stoppen:
    docker stop marktkampagne-container

API-DOKUMENTATION
-----------------
    http://127.0.0.1:8000/docs

API-GESUNDHEITSPRÜFUNG
----------------------
    GET /health

MACHINE-LEARNING-METRIKEN
-------------------------
    GET /metrics

DATENBANKVERBINDUNG
-------------------
Beim lokalen Start mit Python/Uvicorn wird normalerweise localhost
als Datenbankhost verwendet.

Bei der Ausführung innerhalb eines Docker-Containers wird normalerweise
host.docker.internal verwendet, wenn MySQL auf dem Windows-Host läuft.

Die Datenbankzugangsdaten werden über Umgebungsvariablen bereitgestellt.
Sie dürfen nicht in diesem Skript oder in einem öffentlichen GitHub-
Repository gespeichert werden.

===============================================================================
*/


/*
===============================================================================
PROJEKTABSCHLUSS: ERFOLGSKRITERIEN
===============================================================================

Die Datenbankintegration gilt als erfolgreich überprüft, wenn:

[1] Die Hauptdatenbank marktkampagne_db erreichbar ist.
[2] Die Kundendaten korrekt gespeichert sind.
[3] Die Tabelle predictions vorhanden ist.
[4] API-Aufrufe neue Vorhersagen in MySQL speichern.
[5] Die Modelltypen campaign, cluster und spending nachvollziehbar sind.
[6] Die Testdatenbank marktkampagne_test_db separat verwendet wird.
[7] Die FastAPI-Anwendung im Docker-Container gestartet werden kann.

TECHNOLOGIEN
------------
MySQL | SQL | SQLAlchemy | PyMySQL | FastAPI | Machine Learning | Docker


/*
===============================================================================
8. MYSQL-BENUTZERVERWALTUNG UND BERECHTIGUNGEN
===============================================================================

ZIEL
----
Dokumentation des dedizierten MySQL-Testbenutzers.

Der Benutzer marktkampagne_test besitzt Berechtigungen für die
Hauptdatenbank marktkampagne_db und die separate Testdatenbank
marktkampagne_test_db.

Für eine produktive Umgebung wird empfohlen, einen separaten
Datenbankbenutzer mit eingeschränkten Berechtigungen für die
Testdatenbank zu verwenden.

SICHERHEIT
----------
- Keine Passwörter im SQL-Skript speichern.
- Zugangsdaten ausschließlich über Umgebungsvariablen bereitstellen.
- Keine unnötigen Administratorrechte vergeben.
- Der Testbenutzer besitzt derzeit auch Berechtigungen für die Hauptdatenbank.
- Eine vollständige Trennung der Datenbankberechtigungen wird empfohlen.

===============================================================================
*/

-- 8.1 Vorhandenen Testbenutzer überprüfen
SELECT
    user AS Benutzer,
    host AS Zugriffsquelle,
    plugin AS Authentifizierungsverfahren
FROM mysql.user
WHERE user = 'marktkampagne_test';

-- 8.2 Berechtigungen des Testbenutzers überprüfen
SHOW GRANTS FOR 'marktkampagne_test'@'%';

-- 8.3 Zugewiesene Datenbankberechtigungen dokumentieren
-- Aktueller Stand: Berechtigungen für marktkampagne_db.* und marktkampagne_test_db.*
-- Empfohlene Verbesserung: Testbenutzer ausschließlich für marktkampagne_test_db.* berechtigen.

/*
===============================================================================
ENDE DER DATENBANKDOKUMENTATION
===============================================================================
*/
