
from pathlib import Path

import pandas as pd

from sklearn.cluster import KMeans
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

K = 5
RANDOM_STATE = 42
N_INIT = 10


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(DATA_FILE)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    model = KMeans(
        n_clusters=K,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )

    df["K5_CLUSTER"] = model.fit_predict(X_scaled)

    # Identify the smallest cluster
    target_cluster = (
        df["K5_CLUSTER"]
        .value_counts()
        .idxmin()
    )

    subset = df[
        df["K5_CLUSTER"] == target_cluster
    ].copy()

    print(f"Smallest cluster: {target_cluster}")
    print(f"Sample count: {len(subset):,}")
    print(
        f"Percentage: {len(subset) / len(df) * 100:.2f}%"
    )

    # Distribution across wells
    well_summary = (
        subset.groupby("WELL")
        .agg(
            SAMPLE_COUNT=("DEPTH", "size"),
            DEPTH_MIN=("DEPTH", "min"),
            DEPTH_MAX=("DEPTH", "max"),
            GR_MEAN=("GR", "mean"),
            RHOB_MEAN=("RHOB", "mean"),
            NPHI_MEAN=("NPHI", "mean"),
        )
        .reset_index()
    )

    print("\nDISTRIBUTION BY WELL")
    print(well_summary.to_string(index=False))

    # Overall descriptive statistics
    print("\nFEATURE DISTRIBUTION")
    print(
        subset[FEATURES]
        .describe()
        .round(4)
        .to_string()
    )

    # Save diagnostic outputs
    subset.to_csv(
        OUTPUT_DIR / "k5_small_cluster_samples.csv",
        index=False
    )

    well_summary.to_csv(
        OUTPUT_DIR / "k5_small_cluster_by_well.csv",
        index=False
    )

    print("\nSaved:")
    print(OUTPUT_DIR / "k5_small_cluster_samples.csv")
    print(OUTPUT_DIR / "k5_small_cluster_by_well.csv")


if __name__ == "__main__":
    main()

