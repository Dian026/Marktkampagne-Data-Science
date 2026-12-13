
FROM python:3.12-slim

# Arbeitsverzeichnis
WORKDIR /srv

# Python-Einstellungen
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Abhängigkeiten installieren
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Anwendungsdateien kopieren
COPY app/ ./app/
COPY models/ ./models/

# Nicht-root Benutzer erstellen
RUN useradd --create-home appuser \
    && chown -R appuser:appuser /srv

USER appuser

# API-Port
EXPOSE 8000

# FastAPI starten
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
