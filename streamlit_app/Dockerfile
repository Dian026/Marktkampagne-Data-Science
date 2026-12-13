FROM python:3.12-slim

# Arbeitsverzeichnis
WORKDIR /srv

# Python- und Streamlit-Einstellungen
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Abhängigkeiten installieren
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Anwendung kopieren
COPY app.py .

# Nicht-root Benutzer erstellen
RUN useradd --create-home appuser \
    && chown -R appuser:appuser /srv

USER appuser

# Streamlit-Port
EXPOSE 8501

# Streamlit starten
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
