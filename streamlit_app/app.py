"""Streamlit-Oberfläche für die Marktkampagne-API.

Die Oberfläche lädt keine Modelle. Sie sendet die Eingaben per HTTP an die
FastAPI-Anwendung und zeigt die Ergebnisse an.
"""

import json
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 20
MAX_BATCH = 1000

EDUCATION = ["Basic", "2n Cycle", "Graduation", "Master", "PhD"]
MARITAL_STATUS = [
    "Married", "Together", "Single", "Divorced",
    "Widow", "Alone", "Absurd", "YOLO",
]
FIELDS = [
    "age", "education", "marital_status", "income", "kidhome", "teenhome",
    "recency", "num_deals", "num_web", "num_catalog", "num_store",
    "web_visits_month",
]

CAMPAIGN_FIELDS = [
    "Kampagne_1_Akzeptiert",
    "Kampagne_2_Akzeptiert",
    "Kampagne_3_Akzeptiert",
    "Kampagne_4_Akzeptiert",
    "Kampagne_5_Akzeptiert",
]

FIELDS = FIELDS + CAMPAIGN_FIELDS

st.set_page_config(page_title="Marktkampagne – Kundenanalyse", layout="wide")


# ---------- Hilfsfunktionen ----------

def de(value: float, digits: int = 2) -> str:
    """Zahl im deutschen Format (1.234,56)."""
    text = f"{value:,.{digits}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def de_pct(probability: float) -> str:
    return f"{de(probability * 100, 1)} %"


BLUE = "#0068c9"
LIGHT_BLUE = "#83c9ff"

# Deutsche Anzeige der Hinweise aus cluster_stats.json (die Datei bleibt unverändert).
NOTES_DE = {
    "Fisher tests identify associations, not causal relationships.": (
        "Fisher-Tests zeigen Zusammenhänge, aber keine kausalen Beziehungen."
    ),
    "Bootstrap stability measures reproducibility under resampling of the "
    "same dataset; it is not external validation on new customers.": (
        "Die Bootstrap-Stabilität misst die Reproduzierbarkeit bei wiederholter "
        "Stichprobenziehung aus demselben Datensatz; sie ist keine externe "
        "Validierung mit neuen Kundendaten."
    ),
    "Kampagne_3_Akzeptiert is not statistically significant after "
    "Bonferroni correction.": (
        "Kampagne 3 ist nach der Bonferroni-Korrektur nicht statistisch "
        "signifikant."
    ),
    "Campaign 5 should be interpreted cautiously because cluster 1 contains "
    "very few acceptances.": (
        "Kampagne 5 sollte vorsichtig interpretiert werden, da Cluster 1 "
        "sehr wenige Kampagnenannahmen enthält."
    ),
}


def translate_note(note: str) -> str:
    return NOTES_DE.get(note, note)


def campaign_label(name: str) -> str:
    """Kurze Bezeichnung für Diagramme (die Tabelle behält die Originalnamen)."""
    if name == "Antwort_Letzte_Kampagne":
        return "Letzte Kampagne"
    return name.replace("_Akzeptiert", "").replace("_", " ")


def call_api(method: str, path: str, **kwargs):
    """Ruft die API auf und zeigt Fehler verständlich an. Gibt JSON oder None zurück."""
    try:
        response = requests.request(
            method, f"{API_URL}{path}", timeout=TIMEOUT, **kwargs
        )
    except requests.RequestException:
        st.error(f"Die API ist unter {API_URL} nicht erreichbar. Läuft der Container?")
        return None

    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        st.error(f"API-Fehler {response.status_code}: {detail}")
        return None

    return response.json()


def api_status() -> dict | None:
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        return response.json()
    except (requests.RequestException, ValueError):
        return None


# ---------- Seitenleiste ----------

st.sidebar.header("API-Status")
status = api_status()
if status is None:
    st.sidebar.error("API nicht erreichbar")
else:
    if status.get("status") == "ok":
        st.sidebar.success("API bereit")
    else:
        st.sidebar.warning("API eingeschränkt: Modelle fehlen")
    for name, available in status.get("models", {}).items():
        st.sidebar.write(f"{name}: {'verfügbar' if available else 'fehlt'}")
st.sidebar.caption(f"Adresse: {API_URL}")

# ---------- Kopfbereich ----------

st.title("Marktkampagne – Kundenanalyse")

st.caption(
    "Analyse und Prognose der Kampagnenannahme, "
    "Kundensegmentierung und Kundenausgaben "
    "auf Basis von drei Machine-Learning-Modellen."
)

tab_single, tab_batch, tab_history, tab_metrics, tab_cluster = st.tabs(
    [
        "Einzelprognose",
        "Batch (CSV)",
        "Verlauf",
        "Modellkennzahlen",
        "Clusteranalyse",
    ]
)

# ---------- Tab 1: Einzelprognose ----------

with tab_single:
    with st.form("einzelprognose"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Person**")
            age = st.number_input("Alter", min_value=16, max_value=110, value=45)
            education = st.selectbox("Bildungsabschluss", EDUCATION, index=2)
            marital_status = st.selectbox("Familienstand", MARITAL_STATUS)
            income = st.number_input(
                "Jahreseinkommen", min_value=0.0, value=52000.0, step=1000.0
            )

        with col2:
            st.markdown("**Haushalt und Aktivität**")
            kidhome = st.number_input(
                "Kinder im Haushalt", min_value=0, max_value=5, value=0
            )
            teenhome = st.number_input(
                "Jugendliche im Haushalt", min_value=0, max_value=5, value=0
            )
            recency = st.number_input(
                "Tage seit dem letzten Einkauf", min_value=0, max_value=400, value=30
            )
            web_visits_month = st.number_input(
                "Webseitenbesuche pro Monat", min_value=0, value=0
            )

        with col3:
            st.markdown("**Käufe nach Kanal**")
            num_deals = st.number_input("Käufe mit Rabatt", min_value=0, value=0)
            num_web = st.number_input("Käufe im Web", min_value=0, value=0)
            num_catalog = st.number_input("Käufe per Katalog", min_value=0, value=0)
            num_store = st.number_input("Käufe im Geschäft", min_value=0, value=0)

            st.markdown("**Frühere Kampagnen**")
        campaign_cols = st.columns(5)

        campaign_values = []

        for i, col in enumerate(campaign_cols, start=1):
            with col:
                value = st.selectbox(
                    f"Kampagne {i}",
                    options=[0, 1],
                    format_func=lambda x: (
                        "Nicht angenommen" if x == 0 else "Angenommen"
                    ),
                    key=f"campaign_{i}",
                )
                campaign_values.append(value)

        submitted = st.form_submit_button("Prognose berechnen", type="primary")

    if submitted:
        payload = {
            "age": int(age),
            "education": education,
            "marital_status": marital_status,
            "income": float(income),
            "kidhome": int(kidhome),
            "teenhome": int(teenhome),
            "recency": int(recency),
            "num_deals": int(num_deals),
            "num_web": int(num_web),
            "num_catalog": int(num_catalog),
            "num_store": int(num_store),
            "web_visits_month": int(web_visits_month),
            "Kampagne_1_Akzeptiert": campaign_values[0],
            "Kampagne_2_Akzeptiert": campaign_values[1],
            "Kampagne_3_Akzeptiert": campaign_values[2],
            "Kampagne_4_Akzeptiert": campaign_values[3],
            "Kampagne_5_Akzeptiert": campaign_values[4],
        }
        result = call_api("POST", "/predict/all", json=payload)

        if result:
            campaign = result["campaign"]
            cluster = result["cluster"]
            spending = result["spending"]

            st.subheader("Prognoseergebnisse")
            r1, r2, r3 = st.columns(3)

            with r1:
                st.metric(
                    "Annahmewahrscheinlichkeit",
                    de_pct(campaign["probability"]),
                )
                st.progress(min(max(campaign["probability"], 0.0), 1.0))
                st.caption(
                    "Modellentscheidung: "
                    + ("Ja" if campaign["accepts_campaign"] else "Nein")
                )
                st.caption(f"Modell: {campaign['model']}")
                st.caption(
                    "Der Wahrscheinlichkeitswert dient zur Priorisierung "
                    "und ist keine Garantie fuer eine Kampagnenannahme."
                )

            with r2:
                st.metric("Kundensegment (Cluster)", cluster["label"])
                st.caption("Zuordnung durch das Clustering-Modell (K-Means).")

            with r3:
                st.metric(
                   "Prognostizierte Gesamtausgaben",
                    de(spending["predicted_total_spending"]),
                )
                st.caption(f"Einheit: {spending['currency_unit']}")
                st.caption(f"Modell: {spending['model']}")
                st.caption(
    "Die Prognose basiert auf den im Datensatz verwendeten Geldeinheiten."
    )
# ---------- Tab 2: Batch ----------

with tab_batch:
    st.write(
        f"Laden Sie eine CSV-Datei mit bis zu {MAX_BATCH} Kunden hoch. "
        "Die Spalten müssen den Feldnamen der API entsprechen."
    )

    template = pd.DataFrame(
        [
            [45, "Graduation", "Married", 52000, 0, 1, 30, 2, 4, 2, 5, 6, 0, 0, 0, 0, 0],
            [32, "Master", "Single", 78000, 0, 0, 12, 1, 6, 4, 7, 3, 0, 0, 0, 0, 0],
        ],
        columns=FIELDS,
    )
    st.download_button(
        "CSV-Vorlage herunterladen",
        template.to_csv(index=False).encode("utf-8"),
        file_name="kunden_vorlage.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("CSV-Datei auswählen", type="csv")

    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded, sep=None, engine="python")
        except Exception:
            data = None
            st.error("Die Datei konnte nicht gelesen werden.")

        if data is not None:
            missing = [col for col in FIELDS if col not in data.columns]
            if missing:
                st.error(f"Fehlende Spalten: {', '.join(missing)}")
            elif len(data) == 0:
                st.error("Die Datei enthält keine Zeilen.")
            elif len(data) > MAX_BATCH:
                st.error(f"Maximal {MAX_BATCH} Kunden pro Anfrage erlaubt.")
            elif data[FIELDS].isna().any().any():
                st.error("Die Datei enthält leere Werte in den Pflichtspalten.")
            elif not data[CAMPAIGN_FIELDS].isin([0, 1]).all().all():
                st.error(
                    "Die Kampagnenvariablen dürfen nur 0 oder 1 enthalten."
                )
            else:
                data = data[FIELDS]
                st.success(f"CSV-Datei '{uploaded.name}' erfolgreich geprüft.")
                st.write(f"{len(data)} Kunden erkannt.")
                st.dataframe(data.head(10), width="stretch")

                if st.button("Vorhersagen berechnen", type="primary"):
                    records = json.loads(data.to_json(orient="records"))
                    result = call_api(
                        "POST", "/predict/batch", json={"customers": records}
                    )
                    if result:
                        out = data.copy()
                        out["Kampagne_angenommen"] = [
                            r["accepts_campaign"] for r in result["campaign"]
                        ]
                        out["Wahrscheinlichkeit"] = [
                            r["probability"] for r in result["campaign"]
                        ]
                        out["Prioritaet_Rang"] = (
                            out["Wahrscheinlichkeit"]
                            .rank(method="first", ascending=False)
                            .astype(int)
                        )
                        out["Cluster"] = [r["cluster"] for r in result["cluster"]]
                        out["Prognose_Gesamtausgaben"] = [
                            r["predicted_total_spending"] for r in result["spending"]
                        ]
                        out = out.sort_values(
                            "Wahrscheinlichkeit",
                            ascending=False,
                        ).reset_index(drop=True)
                        st.session_state["batch_result"] = out

    if "batch_result" in st.session_state:
        out = st.session_state["batch_result"]

        st.subheader("Ergebnisse")
        m1, m2, m3 = st.columns(3)
        m1.metric("Kunden", len(out))
        m2.metric("Anteil Annahme", de_pct(out["Kampagne_angenommen"].mean()))
        m3.metric(
            "Durchschnittliche Ausgaben", de(out["Prognose_Gesamtausgaben"].mean())
        )

        st.write("Kunden pro Cluster")
        st.bar_chart(out["Cluster"].value_counts().sort_index())

        display_out = out.rename(
            columns={
                "Kampagne_angenommen": "Kampagne angenommen",
                "Wahrscheinlichkeit": "Annahmewahrscheinlichkeit",
                "Prioritaet_Rang": "Prioritaetsrang",
                "Cluster": "Kundensegment",
                "Prognose_Gesamtausgaben": "Prognostizierte Gesamtausgaben",
            }
        ).copy()

        display_out["Annahmewahrscheinlichkeit"] = (
            display_out["Annahmewahrscheinlichkeit"].apply(de_pct)
        )
        display_out["Prognostizierte Gesamtausgaben"] = (
            display_out["Prognostizierte Gesamtausgaben"].apply(de)
        )

        st.dataframe(display_out, width="stretch")
        st.download_button(
            "Ergebnisse als CSV herunterladen",
            out.to_csv(index=False).encode("utf-8"),
            file_name="vorhersagen.csv",
            mime="text/csv",
        )


# ---------- Tab 3: Verlauf ----------

with tab_history:
    st.write("Gespeicherte Vorhersagen aus der Datenbank.")

    history_tabs = st.tabs(
        [
            "Alle Vorhersagen",
            "Neueste Vorhersagen",
        ]
    )

    # ---------- Alle Vorhersagen ----------
    with history_tabs[0]:
        st.write("Vollständiger Verlauf der gespeicherten Vorhersagen.")

        h1, h2 = st.columns(2)

        limit = h1.number_input(
            "Maximale Anzahl",
            min_value=1,
            max_value=500,
            value=50,
            key="hist_limit",
        )

        customer_id = h2.number_input(
            "Kunden-ID (0 = alle)",
            min_value=0,
            value=0,
            key="hist_customer",
        )

        if st.button("Gesamten Verlauf laden", key="load_all_history"):
            params = {"limit": int(limit)}

            if customer_id > 0:
                params["customer_id"] = int(customer_id)

            rows = call_api("GET", "/predictions", params=params)

            if rows is not None:
                if rows:
                    history = pd.json_normalize(rows)
                    history.columns = [
                        c.replace("result.", "") for c in history.columns
                    ]

                    st.caption(f"Anzahl der Einträge: {len(history)}")

                    st.dataframe(
                        history,
                        width="stretch",
                    )

                    st.download_button(
                        "Verlauf als CSV herunterladen",
                        data=history.to_csv(index=False).encode("utf-8-sig"),
                        file_name="vorhersage_verlauf.csv",
                        mime="text/csv",
                        key="download_all_history",
                    )
                else:
                    st.info("Keine gespeicherten Vorhersagen gefunden.")

    # ---------- Neueste Vorhersagen ----------
    with history_tabs[1]:
        st.write(
            "Nur die jeweils neueste Vorhersage pro Kunde und Modell."
        )

        latest_customer_id = st.number_input(
            "Kunden-ID (0 = alle)",
            min_value=0,
            value=0,
            key="latest_customer",
        )

        if st.button(
            "Neueste Vorhersagen laden",
            key="load_latest_history",
        ):
            params = {}

            if latest_customer_id > 0:
                params["customer_id"] = int(latest_customer_id)

            rows = call_api(
                "GET",
                "/predictions/latest",
                params=params,
            )

            if rows is not None:
                if rows:
                    latest_history = pd.json_normalize(rows)
                    latest_history.columns = [
                        c.replace("result.", "")
                        for c in latest_history.columns
                    ]

                    st.caption(
                        f"Anzahl der neuesten Einträge: "
                        f"{len(latest_history)}"
                    )

                    st.dataframe(
                        latest_history,
                        width="stretch",
                    )

                    st.download_button(
                        "Neueste Vorhersagen als CSV herunterladen",
                        data=latest_history.to_csv(
                            index=False
                        ).encode("utf-8-sig"),
                        file_name="neueste_vorhersagen.csv",
                        mime="text/csv",
                        key="download_latest_history",
                    )
                else:
                    st.info("Keine gespeicherten Vorhersagen gefunden.")


# ---------- Tab 4: Modellkennzahlen ----------

with tab_metrics:
  
    st.write("Übersicht der trainierten Machine-Learning-Modelle.")

    if st.button("Kennzahlen laden"):
        metrics = call_api("GET", "/metrics")

        if metrics is not None:
            st.session_state["model_metrics"] = metrics

    metrics_data = st.session_state.get("model_metrics")

    if metrics_data is not None:

        # ---------- 1. Klassifikation ----------

        classification = metrics_data["classification"]

        st.markdown("### 1. Klassifikation – Kampagnenvorhersage")

        st.caption(
            f"Modell: {classification['model']} | "
            f"Trainingsdaten: {classification['n_train']} | "
            f"Testdaten: {classification['n_test']}"
        )

        cols = st.columns(5)

        classification_metrics = [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1-Score", "f1_score"),
            ("ROC-AUC", "roc_auc"),
        ]

        for col, (label, key) in zip(cols, classification_metrics):
            col.metric(
                label,
                f"{classification[key] * 100:.2f} %",
            )

        classification_chart = pd.DataFrame({
            "Kennzahl": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-Score",
                "ROC-AUC",
            ],
            "Wert (%)": [
                classification["accuracy"] * 100,
                classification["precision"] * 100,
                classification["recall"] * 100,
                classification["f1_score"] * 100,
                classification["roc_auc"] * 100,
            ],
        })

        st.altair_chart(
            alt.Chart(classification_chart)
            .mark_bar(color=BLUE)
            .encode(
                x=alt.X(
                    "Kennzahl:N",
                    sort=None,
                    title=None,
                    axis=alt.Axis(labelAngle=0),
                ),
                y=alt.Y("Wert (%):Q", scale=alt.Scale(domain=[0, 100])),
                tooltip=[
                    "Kennzahl",
                    alt.Tooltip("Wert (%):Q", format=".2f"),
                ],
            )
            .properties(height=300, width="container")
        )

        st.info(
            "Interpretation: Das Modell erkennt einen großen Teil "
            "der tatsächlichen Kampagnenannahmen (Recall). "
            "Die Precision zeigt jedoch, dass ein Teil der positiven "
            "Vorhersagen nicht zutrifft."
        )

        st.markdown("#### Bedeutung der Bewertungskennzahlen")

        st.markdown(
            """
            - **Accuracy (81,92 %):** Anteil aller korrekt klassifizierten Kunden.
            - **Precision (38,46 %):** Anteil der positiven Vorhersagen,
              die tatsaechlich eine Kampagnenannahme darstellen.
            - **Recall (70,18 %):** Anteil der tatsaechlichen Annahmen,
              die das Modell erkannt hat.
            - **F1-Score (49,69 %):** Gemeinsame Bewertung von Precision
              und Recall.
            - **ROC-AUC (88,16 %):** Bewertet, wie gut das Modell positive
              und negative Faelle ueber verschiedene Schwellenwerte
              unterscheiden kann.
            """
        )

        st.markdown("#### Entscheidungsgrenze und Priorisierung")

        st.write(
            "Die binaere Modellentscheidung verwendet einen festen "
            "Schwellenwert von 50 %: Ab einer prognostizierten "
            "Wahrscheinlichkeit von 50 % lautet die Entscheidung Ja, "
            "darunter Nein. Die Kundenpriorisierung basiert dagegen "
            "auf dem kontinuierlichen Wahrscheinlichkeitswert. "
            "Ein hoeherer Wert bedeutet eine hoehere Prioritaet, ist "
            "aber keine Garantie fuer eine tatsaechliche Annahme."
        )

        st.markdown("#### Grenzen der Modellbewertung")

        st.warning(
            "Die Kennzahlen wurden anhand eines historischen Testdatensatzes "
            "mit 448 Kunden bewertet. Sie garantieren keine identische "
            "Leistung bei zukuenftigen Kampagnen. Insbesondere die Precision "
            "zeigt, dass positive Vorhersagen mit Unsicherheit verbunden sind. "
            "Die Ergebnisse sollten deshalb regelmaessig mit neuen "
            "Kampagnendaten ueberprueft werden."
        )

        st.divider()

        # ---------- 2. Clustering ----------

        clustering = metrics_data["clustering"]

        st.markdown("### 2. Clustering – Kundensegmentierung")

        cols = st.columns(3)

        cols[0].metric(
            "Silhouette Score",
            f"{clustering['silhouette_score']:.4f}",
        )

        cols[1].metric(
            "Anzahl Kunden",
            f"{clustering['n_customers']:,}".replace(",", "."),
        )

        cols[2].metric(
            "Anzahl Cluster",
            clustering["n_clusters"],
        )

        cluster_distribution = clustering["cluster_distribution"]

        cluster_chart = pd.DataFrame({
            "Cluster": [
                f"Cluster {key}"
                for key in cluster_distribution.keys()
            ],
            "Kunden": list(cluster_distribution.values()),
        })

        st.bar_chart(
            cluster_chart,
            x="Cluster",
            y="Kunden",
        )

        st.warning(
            "Hinweis: Der Silhouette Score wurde auf den "
            "Trainingsdaten berechnet. Er ist keine externe Validierung."
        )

        st.divider()

        # ---------- 3. Regression ----------

        regression = metrics_data["regression"]

        st.markdown("### 3. Regression – Ausgabenprognose")

        st.caption(
            f"Modell: {regression['model']} | "
            f"Trainingsdaten: {regression['n_train']} | "
            f"Testdaten: {regression['n_test']}"
        )

        cols = st.columns(3)

        cols[0].metric(
            "R²",
            f"{regression['r2_score']:.4f}",
        )

        cols[1].metric(
            "MAE",
            f"{regression['mae']:.2f}",
        )

        cols[2].metric(
            "RMSE",
            f"{regression['rmse']:.2f}",
        )

        st.info(
            "Interpretation: Das Modell erklärt rund 75 % der "
            "Varianz der Zielvariable auf den Testdaten. "
            "MAE und RMSE beschreiben die Vorhersagefehler."
        )

        st.caption(
            "Die Modellevaluation basiert auf einem "
            "GroupShuffleSplit mit 80 % Trainings- und 20 % Testdaten "
            "für Klassifikation und Regression."
        )


    st.divider()


    # ---------- 4. Kumulative Gains- und Lift-Analyse ----------

    st.markdown("### 4. Kumulative Gains- und Lift-Analyse")
    st.write(
        "Die Analyse zeigt, wie viele tatsaechliche Kampagnenannahmen "
        "durch die Priorisierung der Kunden mit den hoechsten "
        "prognostizierten Wahrscheinlichkeiten erfasst werden."
    )

    if st.button("Gains- und Lift-Analyse laden"):
        gains_data = call_api("GET", "/gains")
        if gains_data is not None:
            st.session_state["gains_data"] = gains_data

    gains_data = st.session_state.get("gains_data")

    if gains_data is not None:
        curve_df = pd.DataFrame(gains_data["curve"]).rename(
            columns={
                "customers_pct": "Angesprochene Kunden (%)",
                "captured_acceptances_pct": "Erfasste Annahmen (%)",
                "random_baseline_pct": "Zufallsauswahl (%)",
            }
        )

        curve_names = ["Erfasste Annahmen (%)", "Zufallsauswahl (%)"]
        curve_long = curve_df.melt(
            id_vars="Angesprochene Kunden (%)",
            value_vars=curve_names,
            var_name="Kurve",
            value_name="Anteil (%)",
        )

        st.altair_chart(
            alt.Chart(curve_long)
            .mark_line(point=True)
            .encode(
                x=alt.X(
                    "Angesprochene Kunden (%):Q",
                    scale=alt.Scale(domain=[0, 100]),
                    axis=alt.Axis(values=list(range(0, 101, 10))),
                ),
                y=alt.Y(
                    "Anteil (%):Q",
                    scale=alt.Scale(domain=[0, 100]),
                    title="Anteil der erfassten Annahmen (%)",
                ),
                color=alt.Color(
                    "Kurve:N",
                    scale=alt.Scale(domain=curve_names, range=[BLUE, LIGHT_BLUE]),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=[
                    "Kurve",
                    "Angesprochene Kunden (%)",
                    alt.Tooltip("Anteil (%):Q", format=".2f"),
                ],
            )
            .properties(height=350, width="container")
        )

        st.caption(
            f"Testdaten: {gains_data['n_test']} Kunden | "
            f"Tatsächliche Annahmen: {gains_data['n_acceptances']} | "
            f"Basisrate: {gains_data['base_rate_pct']:.2f} % | "
            f"ROC-AUC: {gains_data['roc_auc']:.4f}"
        )

        lift_df = pd.DataFrame(gains_data["lift_table"]).rename(
            columns={
                "top_pct": "Kundenanteil (%)",
                "n_customers": "Kunden",
                "n_acceptances": "Erfasste Annahmen",
                "capture_pct": "Erfasste Annahmen (%)",
                "acceptance_rate_pct": "Annahmequote (%)",
                "lift": "Lift",
            }
        )

        st.markdown("#### Lift nach Zielgruppengroesse")
        st.dataframe(lift_df, width="stretch", hide_index=True)

        st.info(
            "Interpretation: Die Priorisierung der 10 % Kunden mit den "
            "hoechsten prognostizierten Wahrscheinlichkeiten erfasst "
            "57,89 % der tatsaechlichen Annahmen im historischen Testdatensatz. "
            "Der Lift vergleicht die Annahmequote der ausgewaehlten Gruppe "
            "mit der Basisrate."
        )

        st.caption(
            "Hinweis: Gains und Lift basieren auf einem historischen "
            "Testdatensatz. Die Ergebnisse sind keine Garantie fuer "
            "zukuenftige Kampagnen."
        )

    st.divider()

    st.markdown("### Feature Importance – Kampagnenvorhersage")
    st.write(
        "Die Grafik zeigt, welche Variablen für die Vorhersagen "
        "des RandomForestClassifier besonders wichtig sind."
    )

   
    if st.button("Feature Importance laden"):
        importance_data = call_api("GET", "/feature-importance")

        if importance_data is not None:
            st.session_state["feature_importance_data"] = importance_data

    importance_data = st.session_state.get("feature_importance_data")

    if importance_data is not None:
        features = importance_data.get("features", [])

        if features:
            feature_labels = {
                "recency": "Letzter Einkauf (Tage)",
                "income": "Einkommen",
                "num_catalog": "Katalogkäufe",
                "num_web": "Onlinekäufe",
                "num_store": "Filialkäufe",
                "web_visits_month": "Webbesuche pro Monat",
                "num_deals": "Käufe mit Rabatt",
                "age": "Alter",
                "kidhome": "Kleine Kinder im Haushalt",
                "teenhome": "Jugendliche im Haushalt",
                "education": "Bildungsniveau",
                "marital_status": "Familienstand",
                "Kampagne_1_Akzeptiert": "Kampagne 1 akzeptiert",
                "Kampagne_2_Akzeptiert": "Kampagne 2 akzeptiert",
                "Kampagne_3_Akzeptiert": "Kampagne 3 akzeptiert",
                "Kampagne_4_Akzeptiert": "Kampagne 4 akzeptiert",
                "Kampagne_5_Akzeptiert": "Kampagne 5 akzeptiert",
            }

            importance_df = pd.DataFrame(features)

            importance_df["Bezeichnung"] = (
                importance_df["feature"]
                .map(feature_labels)
                .fillna(importance_df["feature"])
            )

            importance_df = importance_df.sort_values(
                "importance",
                ascending=False,
            )

            chart_df = importance_df[
                ["Bezeichnung", "importance_percent"]
            ].rename(
                columns={
                    "Bezeichnung": "Variable",
                    "importance_percent": "Wichtigkeit (%)",
                }
            )

            st.altair_chart(
                alt.Chart(chart_df)
                .mark_bar(color=BLUE)
                .encode(
                    x=alt.X(
                       "Wichtigkeit (%):Q",
                       title="Wichtigkeit (%)",
                       axis=alt.Axis(tickMinStep=2),
                     ),
                    y=alt.Y(
                        "Variable:N",
                        sort="-x",
                        title=None,
                        axis=alt.Axis(labelLimit=260),
                    ),
                    tooltip=[
                        "Variable",
                        alt.Tooltip("Wichtigkeit (%):Q", format=".2f"),
                    ],
                )
                .properties(height=26 * len(chart_df), width="container")
            )

            st.dataframe(
                chart_df,
                width="stretch",
                hide_index=True,
            )

            st.caption(
                f"Modell: {importance_data['model']} | "
                f"Methode: {importance_data['method']} | "
                f"Variablen: {importance_data['n_features']}"
            )

            st.info(
                "Hinweis: Die Feature Importance zeigt die relative "
                "Bedeutung einer Variable im Modell. Sie zeigt nicht, "
                "ob eine Variable die Annahmewahrscheinlichkeit erhöht "
                "oder verringert. Die Werte sind keine kausalen Effekte."
            )
        else:
            st.warning("Keine Feature-Importance-Daten verfügbar.")



# ---------- Tab 5: Clusteranalyse ----------

with tab_cluster:
    st.subheader("Statistische Analyse der Kundensegmente")
    st.write(
        "Vergleich der beiden Kundengruppen, Kampagnenannahme "
        "und Stabilität der Clusterbildung."
    )

    if st.button("Clusteranalyse laden"):
        stats = call_api("GET", "/cluster/stats")

        if stats is not None:
            metadata = stats["metadata"]
            profiles = stats["cluster_profiles"]
            bootstrap = stats["bootstrap_stability"]
            campaigns = stats["campaign_tests"]

            # ---------- Überblick ----------
            st.markdown("### Überblick")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Anzahl Kunden",
                f'{metadata["n_customers"]:,}'.replace(",", "."),
            )
            col2.metric(
                "Anzahl Cluster",
                metadata["n_clusters"],
            )
            col3.metric(
                "Bootstrap-Iterationen",
                bootstrap["n_iterations"],
            )

            st.divider()

            # ---------- Clusterprofile ----------
            st.markdown("### Kundenprofile im Vergleich")

            profile_labels = {
                "n_customers": "Kundenanzahl",
                "age_mean": "Durchschnittsalter",
                "income_mean": "Durchschnittliches Einkommen",
                "kidhome_mean": "Kinder im Haushalt",
                "teenhome_mean": "Jugendliche im Haushalt",
                "recency_mean": "Letzter Kauf (Tage)",
                "num_deals_mean": "Käufe mit Rabatt",
                "num_web_mean": "Web-Käufe",
                "num_catalog_mean": "Katalog-Käufe",
                "num_store_mean": "Filialkäufe",
                "web_visits_month_mean": "Webbesuche pro Monat",
                "total_spending_mean": "Gesamtausgaben",
            }

            profile_df = pd.DataFrame.from_dict(
                profiles, orient="index"
            )
            profile_df.index = [
                f"Cluster {cluster}" for cluster in profile_df.index
            ]
            profile_df.index.name = "Kundensegment"

            profile_df = profile_df.rename(columns=profile_labels)

            st.dataframe(
                profile_df.round(2),
                width="stretch",
            )

            st.markdown("#### Gesamtausgaben pro Cluster")

            spending_df = pd.DataFrame(
                {
                    "Cluster": [
                        "Cluster 0",
                        "Cluster 1",
                    ],
                    "Gesamtausgaben": [
                        profiles["0"]["total_spending_mean"],
                        profiles["1"]["total_spending_mean"],
                    ],
                }
            ).set_index("Cluster")

            st.bar_chart(spending_df)

      
            st.divider()

            # ---------- Geschäftliche Erkenntnisse ----------
            st.markdown("### Geschäftliche Erkenntnisse und Empfehlungen")

            cluster_0 = profiles["0"]
            cluster_1 = profiles["1"]

   
            
            insight_col1, insight_col2 = st.columns(2)

            with insight_col1:
                st.markdown("#### Cluster 0 – Hoher Kundenwert")

                st.metric(
                    "Anzahl Kunden",
                    f'{cluster_0["n_customers"]:,}'.replace(",", "."),
                )

                st.metric(
                    "Durchschnittliches Einkommen",
                    f'{cluster_0["income_mean"]:,.0f} Einheiten'.replace(",", "."),
                )

                st.metric(
                    "Durchschnittliche Gesamtausgaben",
                    f'{cluster_0["total_spending_mean"]:,.2f}'
                    .replace(",", "X").replace(".", ",").replace("X", ".")
                  + " Einheiten",
                )

                st.info(
                    "**Handlungsempfehlung:** "
                    "Ausgabenstarke Kunden über Katalog- und Filialkanäle "
                    "mit gezielten Kundenbindungsangeboten ansprechen; "
                    "**Risiko:** unnötige Kontaktkosten bei bereits aktiven Kunden."
                )

            with insight_col2:
                st.markdown("#### Cluster 1 – Digitales Potenzial")

                st.metric(
                    "Anzahl Kunden",
                    f'{cluster_1["n_customers"]:,}'.replace(",", "."),
                )

                st.metric(
                    "Durchschnittliches Einkommen",
                    f'{cluster_1["income_mean"]:,.0f} Einheiten'.replace(",", "."),
                )

                st.metric(
                    "Webbesuche pro Monat",
                    f'{cluster_1["web_visits_month_mean"]:,.2f}'
                    .replace(",", "X").replace(".", ",").replace("X", "."),
                )

                st.metric(
                    "Durchschnittliche Gesamtausgaben",
                    f'{cluster_1["total_spending_mean"]:,.2f}'
                    .replace(",", "X").replace(".", ",").replace("X", ".")
                   + " Einheiten",
                )

                st.info(
                    "**Handlungsempfehlung:** "
                    "Kunden mit häufigen Webbesuchen und niedrigen Ausgaben "
                    "über digitale Angebote zur Kaufconversion ansprechen; "
                    "**Risiko:** viele Besuche ohne anschließenden Kauf."
                )

            st.caption(
                "Hinweis: Die Empfehlungen sind datenbasierte Hypothesen. "
                "Ihre tatsächliche Wirkung muss durch weitere Kampagnentests "
                "überprüft werden."
            )

            st.divider()

            # ---------- Kampagnenanalyse ----------
            st.markdown("### Kampagnenannahme nach Cluster")

            campaign_df = pd.DataFrame(campaigns)

            campaign_df["significant_after_correction"] = (
                campaign_df["significant_after_correction"]
                .map({True: "Ja", False: "Nein"})
            )

            campaign_df = campaign_df.rename(
                columns={
                    "campaign": "Kampagne",
                    "accepted_cluster_0": "Annahmen Cluster 0",
                    "accepted_cluster_1": "Annahmen Cluster 1",
                    "acceptance_rate_cluster_0_pct": "Annahme Cluster 0 (%)",
                    "acceptance_rate_cluster_1_pct": "Annahme Cluster 1 (%)",
                    "difference_percentage_points": "Differenz (Prozentpunkte)",
                    "p_value_bonferroni": "p-Wert (Bonferroni)",
                    "significant_after_correction": "Signifikant",
                }
            )

            st.dataframe(
                campaign_df[
                    [
                        "Kampagne",
                        "Annahmen Cluster 0",
                        "Annahmen Cluster 1",
                        "Annahme Cluster 0 (%)",
                        "Annahme Cluster 1 (%)",
                        "Differenz (Prozentpunkte)",
                        "p-Wert (Bonferroni)",
                        "Signifikant",
                    ]
                ].round(4),
                width="stretch",
            )

            st.markdown("#### Annahmequoten im Vergleich")

            campaign_order = [
                campaign_label(item["campaign"]) for item in campaigns
            ]
            acceptance_chart = pd.DataFrame(
                [
                    {
                        "Kampagne": campaign_label(item["campaign"]),
                        "Cluster": f"Cluster {cluster_id}",
                        "Annahmequote (%)": item[
                            f"acceptance_rate_cluster_{cluster_id}_pct"
                        ],
                    }
                    for item in campaigns
                    for cluster_id in (0, 1)
                ]
            )

            st.altair_chart(
                alt.Chart(acceptance_chart)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "Kampagne:N",
                        sort=campaign_order,
                        title=None,
                        axis=alt.Axis(labelAngle=0),
                    ),
                    xOffset=alt.XOffset("Cluster:N"),
                    y=alt.Y(
                        "Annahmequote (%):Q",
                        scale=alt.Scale(domain=[0, 25]),
                    ),
                    color=alt.Color(
                        "Cluster:N",
                        scale=alt.Scale(
                            domain=["Cluster 0", "Cluster 1"],
                            range=[BLUE, LIGHT_BLUE],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=[
                        "Kampagne",
                        "Cluster",
                        alt.Tooltip("Annahmequote (%):Q", format=".2f"),
                    ],
                )
                .properties(height=320, width="container")
            )

            st.divider()


            # ---------- Bootstrap-Stabilität ----------
            st.markdown("### Stabilität der Clusterbildung")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "ARI-Mittelwert",
                f'{bootstrap["ari_mean"]:.4f}',
            )
            col2.metric(
                "ARI-Median",
                f'{bootstrap["ari_median"]:.4f}',
            )
            col3.metric(
                "ARI-Standardabweichung",
                f'{bootstrap["ari_std"]:.4f}',
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "ARI-Minimum",
                f'{bootstrap["ari_min"]:.4f}',
            )
            col2.metric(
                "ARI-Maximum",
                f'{bootstrap["ari_max"]:.4f}',
            )

            st.write(
                f'Anteil Cluster 0: '
                f'{bootstrap["mean_cluster_0_share_pct"]:.2f} %'
            )
            st.write(
                f'Anteil Cluster 1: '
                f'{bootstrap["mean_cluster_1_share_pct"]:.2f} %'
            )

            st.divider()

            # ---------- Interpretation ----------
            st.markdown("### Statistische Hinweise")

            for note in stats["interpretation_notes"]:
                st.info(translate_note(note))

            st.caption(
                "Quelle: cluster_stats.json – "
                "bereitgestellt über die FastAPI-Schnittstelle."
            )
