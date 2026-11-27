
from pathlib import Path

import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "project_a_ml"
    / "processed"
    / "electrofacies_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "project_a_ml"
    / "outputs"
    / "metrics"
)

FEATURES = ["GR", "RHOB", "NPHI"]

K_VALUES = range(2, 9)
RANDOM_STATE = 42
N_INIT = 10
SILHOUETTE_SAMPLE_SIZE = 10_000


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    df[FEATURES] = df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df = df.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    df = df.dropna(
        subset=FEATURES
    ).copy()

    return df


def evaluate_cluster_counts(df):
    X = df[FEATURES]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    metrics_results = []
    profile_results = []

    for k in K_VALUES:
        print(f"Evaluating k={k}...")

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=N_INIT
        )

        labels = model.fit_predict(X_scaled)

        silhouette = silhouette_score(
            X_scaled,
            labels,
            sample_size=min(
                SILHOUETTE_SAMPLE_SIZE,
                len(X_scaled)
            ),
            random_state=RANDOM_STATE
        )

        db_index = davies_bouldin_score(
            X_scaled,
            labels
        )

        ch_index = calinski_harabasz_score(
            X_scaled,
            labels
        )

        counts = pd.Series(labels).value_counts()

        metrics_results.append({
            "K": k,
            "SILHOUETTE_SCORE": silhouette,
            "DAVIES_BOULDIN_SCORE": db_index,
            "CALINSKI_HARABASZ_SCORE": ch_index,
            "INERTIA": model.inertia_,
            "MIN_CLUSTER_SIZE": int(counts.min()),
            "MAX_CLUSTER_SIZE": int(counts.max()),
            "MIN_CLUSTER_PERCENTAGE": (
                counts.min() / len(labels) * 100
            ),
        })

        profile_df = df[FEATURES].copy()
        profile_df["CLUSTER"] = labels

        profile = (
            profile_df.groupby("CLUSTER")
            .agg(
                SAMPLE_COUNT=("GR", "size"),
                GR_MEAN=("GR", "mean"),
                RHOB_MEAN=("RHOB", "mean"),
                NPHI_MEAN=("NPHI", "mean"),
            )
            .reset_index()
        )

        profile["K"] = k
        profile["SAMPLE_PERCENTAGE"] = (
            profile["SAMPLE_COUNT"]
            / len(profile_df)
            * 100
        )

        profile_results.append(profile)

    metrics_df = pd.DataFrame(metrics_results)
    profiles_df = pd.concat(
        profile_results,
        ignore_index=True
    )

    return metrics_df, profiles_df


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading electrofacies dataset...")
    df = load_data()

    print(f"Valid samples: {len(df):,}")
    print("\nStarting cluster optimization...")

    metrics_df, profiles_df = evaluate_cluster_counts(df)

    metrics_path = (
        OUTPUT_DIR / "cluster_optimization_metrics.csv"
    )

    profiles_path = (
        OUTPUT_DIR / "cluster_optimization_profiles.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    profiles_df.to_csv(
        profiles_path,
        index=False
    )

    print("\nCLUSTER OPTIMIZATION COMPLETED")
    print("-" * 65)

    print(
        metrics_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nSaved outputs:")
    print(metrics_path)
    print(profiles_path)


if __name__ == "__main__":
    main()
