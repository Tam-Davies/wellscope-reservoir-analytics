
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = (
    PROJECT_ROOT
    / "data"
    / "project_a_ml"
    / "outputs"
    / "metrics"
)

CANDIDATE_K = [2, 4, 5]


def main():
    optimization_file = (
        METRICS_DIR / "cluster_optimization_metrics.csv"
    )

    stability_file = (
        METRICS_DIR / "model_stability_summary.csv"
    )

    profiles_file = (
        METRICS_DIR / "cluster_optimization_profiles.csv"
    )

    optimization = pd.read_csv(optimization_file)
    stability = pd.read_csv(stability_file)
    profiles = pd.read_csv(profiles_file)

    optimization = optimization[
        optimization["K"].isin(CANDIDATE_K)
    ].copy()

    stability = stability[
        stability["K"].isin(CANDIDATE_K)
    ].copy()

    # Combine model quality and initialization stability.
    comparison = optimization.merge(
        stability,
        on="K",
        how="inner"
    )

    # Summarize cluster population characteristics.
    profile_summary = (
        profiles[profiles["K"].isin(CANDIDATE_K)]
        .groupby("K")
        .agg(
            NUMBER_OF_CLUSTERS=("CLUSTER", "nunique"),
            SMALLEST_CLUSTER_SAMPLES=(
                "SAMPLE_COUNT", "min"
            ),
            LARGEST_CLUSTER_SAMPLES=(
                "SAMPLE_COUNT", "max"
            ),
            MEAN_CLUSTER_GR=("GR_MEAN", "mean"),
            MEAN_CLUSTER_RHOB=("RHOB_MEAN", "mean"),
            MEAN_CLUSTER_NPHI=("NPHI_MEAN", "mean"),
        )
        .reset_index()
    )

    comparison = comparison.merge(
        profile_summary,
        on="K",
        how="left"
    )

    # Rank metrics independently.
    comparison["SILHOUETTE_RANK"] = (
        comparison["SILHOUETTE_SCORE"]
        .rank(ascending=False, method="min")
    )

    comparison["DAVIES_BOULDIN_RANK"] = (
        comparison["DAVIES_BOULDIN_SCORE"]
        .rank(ascending=True, method="min")
    )

    comparison["CALINSKI_HARABASZ_RANK"] = (
        comparison["CALINSKI_HARABASZ_SCORE"]
        .rank(ascending=False, method="min")
    )

    comparison["STABILITY_RANK"] = (
        comparison["MEAN_ARI"]
        .rank(ascending=False, method="min")
    )

    comparison["AVERAGE_METRIC_RANK"] = comparison[
        [
            "SILHOUETTE_RANK",
            "DAVIES_BOULDIN_RANK",
            "CALINSKI_HARABASZ_RANK",
            "STABILITY_RANK",
        ]
    ].mean(axis=1)

    comparison = comparison.sort_values("K")

    output_file = (
        METRICS_DIR / "candidate_model_comparison.csv"
    )

    comparison.to_csv(
        output_file,
        index=False
    )

    display_columns = [
        "K",
        "SILHOUETTE_SCORE",
        "DAVIES_BOULDIN_SCORE",
        "CALINSKI_HARABASZ_SCORE",
        "MEAN_ARI",
        "MIN_ARI",
        "MIN_CLUSTER_PERCENTAGE",
        "AVERAGE_METRIC_RANK",
    ]

    print("\nCANDIDATE MODEL COMPARISON")
    print("-" * 90)

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nSaved:")
    print(output_file)


if __name__ == "__main__":
    main()
