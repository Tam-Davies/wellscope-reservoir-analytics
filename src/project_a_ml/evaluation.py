
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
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
)

METRICS_DIR = OUTPUT_DIR / "metrics"
MODELS_DIR = OUTPUT_DIR / "models"

FEATURES = ["GR", "RHOB", "NPHI"]

N_CLUSTERS = 4
RANDOM_STATE = 42
N_INIT = 10
SILHOUETTE_SAMPLE_SIZE = 10_000


def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    missing = [
        feature for feature in FEATURES
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    df[FEATURES] = df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=FEATURES
    ).copy()

    if len(df) <= N_CLUSTERS:
        raise ValueError(
            "Not enough valid samples for clustering."
        )

    return df


def build_model():
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "kmeans",
                KMeans(
                    n_clusters=N_CLUSTERS,
                    random_state=RANDOM_STATE,
                    n_init=N_INIT
                )
            )
        ]
    )


def evaluate_model(model, X):
    labels = model.predict(X)
    unique_clusters = np.unique(labels)

    if len(unique_clusters) < 2:
        raise ValueError(
            "Evaluation requires at least two clusters."
        )

    sample_size = min(
        SILHOUETTE_SAMPLE_SIZE,
        len(X)
    )

    silhouette = silhouette_score(
        model.named_steps["scaler"].transform(X),
        labels,
        sample_size=sample_size,
        random_state=RANDOM_STATE
        if sample_size < len(X)
        else None
    )

    scaled_X = model.named_steps["scaler"].transform(X)

    db_index = davies_bouldin_score(
        scaled_X,
        labels
    )

    ch_index = calinski_harabasz_score(
        scaled_X,
        labels
    )

    return {
        "model": "KMeans",
        "n_clusters": N_CLUSTERS,
        "n_samples": len(X),
        "n_features": len(FEATURES),
        "features": ", ".join(FEATURES),
        "scaler": "StandardScaler",
        "random_state": RANDOM_STATE,
        "n_init": N_INIT,
        "silhouette_score": float(silhouette),
        "davies_bouldin_score": float(db_index),
        "calinski_harabasz_score": float(ch_index),
        "silhouette_sample_size": sample_size,
    }


def create_cluster_summary(df):
    summary = (
        df.groupby("KMEANS_CLUSTER")
        .agg(
            SAMPLE_COUNT=("KMEANS_CLUSTER", "size"),
            GR_MEAN=("GR", "mean"),
            GR_STD=("GR", "std"),
            RHOB_MEAN=("RHOB", "mean"),
            RHOB_STD=("RHOB", "std"),
            NPHI_MEAN=("NPHI", "mean"),
            NPHI_STD=("NPHI", "std"),
        )
        .reset_index()
    )

    summary["SAMPLE_PERCENTAGE"] = (
        summary["SAMPLE_COUNT"]
        / len(df)
        * 100
    )

    return summary


def main():
    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading electrofacies dataset...")
    df = load_dataset()

    X = df[FEATURES]

    print(f"Valid samples: {len(df):,}")
    print("Fitting baseline K-Means model...")

    model = build_model()
    model.fit(X)

    df["KMEANS_CLUSTER"] = model.predict(X)

    print("Calculating evaluation metrics...")
    metrics = evaluate_model(model, X)

    cluster_summary = create_cluster_summary(df)

    # Save evaluation metrics
    metrics_path = METRICS_DIR / "baseline_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4
        )

    pd.DataFrame([metrics]).to_csv(
        METRICS_DIR / "baseline_metrics.csv",
        index=False
    )

    # Save cluster statistics
    cluster_summary.to_csv(
        METRICS_DIR / "baseline_cluster_summary.csv",
        index=False
    )

    # Save labelled samples separately
    df.to_csv(
        PROJECT_ROOT
        / "data"
        / "project_a_ml"
        / "processed"
        / "baseline_clustered_samples.csv",
        index=False
    )

    # Save fitted pipeline
    joblib.dump(
        model,
        MODELS_DIR / "baseline_kmeans_pipeline.joblib"
    )

    print("\nBASELINE EVALUATION COMPLETED")
    print("-" * 50)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nCLUSTER SUMMARY")
    print(cluster_summary.to_string(index=False))

    print("\nSaved outputs:")
    print(metrics_path)
    print(METRICS_DIR / "baseline_metrics.csv")
    print(METRICS_DIR / "baseline_cluster_summary.csv")
    print(MODELS_DIR / "baseline_kmeans_pipeline.joblib")


if __name__ == "__main__":
    main()
