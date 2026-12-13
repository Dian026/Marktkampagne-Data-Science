from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score

from app.features import FEATURES
from train import load_data


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "clustering_model.joblib"
OUTPUT_PATH = ROOT / "models" / "cluster_stats_preview.json"

CAMPAIGNS = [
    "Kampagne_1_Akzeptiert",
    "Kampagne_2_Akzeptiert",
    "Kampagne_3_Akzeptiert",
    "Kampagne_4_Akzeptiert",
    "Kampagne_5_Akzeptiert",
    "Antwort_Letzte_Kampagne",
]

N_ITERATIONS = 30
RANDOM_STATE = 42
ALPHA = 0.05


def main():
    print("Lade Daten und aktuelles Clustering-Modell ...")

    df, y_class, y_reg = load_data()

    bundle = joblib.load(MODEL_PATH)
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]

    X = df[FEATURES].copy()
    X_transformed = preprocessor.transform(X)

    original_labels = model.predict(X_transformed)
    n_customers = len(df)

    print("Kunden:", n_customers)
    print("Clusterverteilung:",
          dict(pd.Series(original_labels).value_counts().sort_index()))

    # ---------- Clusterprofile ----------
    profile_columns = [
        "age", "income", "kidhome", "teenhome", "recency",
        "num_deals", "num_web", "num_catalog", "num_store",
        "web_visits_month", "total_spending",
    ]

    profile_data = df[profile_columns].copy()
    profile_data["cluster"] = original_labels

    cluster_profiles = {}
    for cluster_id in sorted(np.unique(original_labels)):
        subset = profile_data[profile_data["cluster"] == cluster_id]
        profile = {"n_customers": int(len(subset))}

        for column in profile_columns:
            profile[f"{column}_mean"] = round(
                float(subset[column].mean()), 2
            )

        cluster_profiles[str(int(cluster_id))] = profile

    # ---------- Fisher-Exakt-Tests ----------
    campaign_tests = []
    n_tests = len(CAMPAIGNS)
    bonferroni_threshold = ALPHA / n_tests

    for campaign in CAMPAIGNS:
        values = pd.to_numeric(df[campaign], errors="coerce")

        if values.isna().any():
            raise ValueError(f"Fehlende Werte in {campaign}")

        accepted_0 = int(((original_labels == 0) & (values == 1)).sum())
        accepted_1 = int(((original_labels == 1) & (values == 1)).sum())

        total_0 = int((original_labels == 0).sum())
        total_1 = int((original_labels == 1).sum())

        rejected_0 = total_0 - accepted_0
        rejected_1 = total_1 - accepted_1

        # Gleiche Orientierung wie im bisherigen JSON:
        # Odds Ratio = (Ablehnungen 0 * Annahmen 1) /
        #              (Annahmen 0 * Ablehnungen 1)
        table = [
            [rejected_0, accepted_0],
            [rejected_1, accepted_1],
        ]

        odds_ratio, p_value = fisher_exact(table, alternative="two-sided")
        corrected_p = min(float(p_value) * n_tests, 1.0)

        rate_0 = accepted_0 / total_0 * 100
        rate_1 = accepted_1 / total_1 * 100

        campaign_tests.append({
            "campaign": campaign,
            "accepted_cluster_0": accepted_0,
            "accepted_cluster_1": accepted_1,
            "acceptance_rate_cluster_0_pct": round(rate_0, 2),
            "acceptance_rate_cluster_1_pct": round(rate_1, 2),
            "difference_percentage_points": round(rate_0 - rate_1, 2),
            "odds_ratio": float(f"{odds_ratio:.8g}"),
            "p_value": float(f"{p_value:.8g}"),
            "p_value_bonferroni": float(f"{corrected_p:.8g}"),
            "significant_after_correction": bool(
                corrected_p < ALPHA
            ),
        })

    # ---------- Bootstrap-Stabilität ----------
    rng = np.random.default_rng(RANDOM_STATE)
    ari_values = []
    cluster_0_shares = []
    cluster_1_shares = []

    for iteration in range(N_ITERATIONS):
        sample_indices = rng.choice(
            n_customers, size=n_customers, replace=True
        )
        X_bootstrap = X_transformed[sample_indices]

        bootstrap_model = clone(model)
        bootstrap_model.fit(X_bootstrap)

        bootstrap_labels = bootstrap_model.predict(X_transformed)

        ari = adjusted_rand_score(
            original_labels, bootstrap_labels
        )
        ari_values.append(float(ari))

        counts = np.bincount(bootstrap_labels, minlength=2)
        cluster_0_shares.append(counts[0] / n_customers * 100)
        cluster_1_shares.append(counts[1] / n_customers * 100)

        print(
            f"Bootstrap {iteration + 1:02d}/{N_ITERATIONS}: "
            f"ARI = {ari:.4f}"
        )

    bootstrap_stability = {
        "n_iterations": N_ITERATIONS,
        "random_state": RANDOM_STATE,
        "ari_mean": round(float(np.mean(ari_values)), 4),
        "ari_median": round(float(np.median(ari_values)), 4),
        "ari_min": round(float(np.min(ari_values)), 4),
        "ari_max": round(float(np.max(ari_values)), 4),
        "ari_std": round(float(np.std(ari_values)), 4),
        "mean_cluster_0_share_pct": round(
            float(np.mean(cluster_0_shares)), 2
        ),
        "mean_cluster_1_share_pct": round(
            float(np.mean(cluster_1_shares)), 2
        ),
    }

    # ---------- Hinweise ----------
    interpretation_notes = [
        "Fisher tests identify associations, not causal relationships.",
        "Bootstrap stability measures reproducibility under resampling "
        "of the same dataset; it is not external validation on new customers.",
    ]

    for item in campaign_tests:
        if not item["significant_after_correction"]:
            interpretation_notes.append(
                f"{item['campaign']} is not statistically significant "
                "after Bonferroni correction."
            )

    campaign_5 = next(
        item for item in campaign_tests
        if item["campaign"] == "Kampagne_5_Akzeptiert"
    )
    if campaign_5["accepted_cluster_1"] <= 5:
        interpretation_notes.append(
            "Campaign 5 should be interpreted cautiously because "
            "cluster 1 contains very few acceptances."
        )

    result = {
        "metadata": {
            "dataset": "Marktkampagne.csv",
            "n_customers": n_customers,
            "n_clusters": int(len(np.unique(original_labels))),
            "statistical_analysis": {
                "fisher_test": "two-sided",
                "multiple_testing_correction": "Bonferroni",
                "number_of_tests": n_tests,
                "alpha": ALPHA,
                "bonferroni_threshold": bonferroni_threshold,
            },
            "bootstrap": {
                "method": "Resampling with replacement",
                "n_iterations": N_ITERATIONS,
                "random_state": RANDOM_STATE,
                "comparison_metric": "Adjusted Rand Index",
                "comparison": (
                    "Bootstrap clustering labels versus original "
                    "model labels on all original customers"
                ),
            },
        },
        "cluster_profiles": cluster_profiles,
        "campaign_tests": campaign_tests,
        "bootstrap_stability": bootstrap_stability,
        "interpretation_notes": interpretation_notes,
    }

    OUTPUT_PATH.write_text(
        json.dumps(result, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nVorschau gespeichert:", OUTPUT_PATH)
    print("Clusterprofile:", json.dumps(
        cluster_profiles, indent=2, ensure_ascii=False
    ))
    print("Bootstrap:", json.dumps(
        bootstrap_stability, indent=2, ensure_ascii=False
    ))
    print("Fisher-Tests:")
    for item in campaign_tests:
        print(
            item["campaign"],
            "| Rate C0:", item["acceptance_rate_cluster_0_pct"],
            "| Rate C1:", item["acceptance_rate_cluster_1_pct"],
            "| p korrigiert:", item["p_value_bonferroni"],
            "| signifikant:", item["significant_after_correction"],
        )


if __name__ == "__main__":
    main()
