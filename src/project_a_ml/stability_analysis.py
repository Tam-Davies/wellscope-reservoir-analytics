
from pathlib import Path
from itertools import combinations

import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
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

CANDIDATE_K = [2, 4, 5]
RANDOM_SEEDS = [11, 21, 32, 42, 52]

N_INIT = 10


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

    df = df.dropna(subset=FEATURES).copy()

    return df


def run_stability_analysis(df):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    run_records = []
    pairwise_records = []

    for k in CANDIDATE_K:
        print(f"\nTesting k={k}...")

        labels_by_seed = {}

        for seed in RANDOM_SEEDS:
            model = KMeans(
                n_clusters=k,
                random_state=seed,
                n_init=N_INIT
            )

            labels = model.fit_predict(X_scaled)
            labels_by_seed[seed] = labels

            cluster_counts = pd.Series(labels).value_counts()

            min_size = int(cluster_counts.min())
            max_size = int(cluster_counts.max())

            run_records.append({
                "K": k,
                "RANDOM_SEED": seed,
                "INERTIA": float(model.inertia_),
                "MIN_CLUSTER_SIZE": min_size,
                "MAX_CLUSTER_SIZE": max_size,
                "MIN_CLUSTER_PERCENTAGE": (
                    min_size / len(labels) * 100
                ),
            })

        for seed_a, seed_b in combinations(RANDOM_SEEDS, 2):
            ari = adjusted_rand_score(
                labels_by_seed[seed_a],
                labels_by_seed[seed_b]
            )

            pairwise_records.append({
                "K": k,
                "SEED_A": seed_a,
                "SEED_B": seed_b,
                "ADJUSTED_RAND_INDEX": float(ari),
            })

    runs_df = pd.DataFrame(run_records)
    pairs_df = pd.DataFrame(pairwise_records)

    summary_df = (
        pairs_df.groupby("K")
        .agg(
            PAIRWISE_COMPARISONS=(
                "ADJUSTED_RAND_INDEX", "count"
            ),
            MEAN_ARI=(
                "ADJUSTED_RAND_INDEX", "mean"
            ),
            STD_ARI=(
                "ADJUSTED_RAND_INDEX", "std"
            ),
            MIN_ARI=(
                "ADJUSTED_RAND_INDEX", "min"
            ),
            MAX_ARI=(
                "ADJUSTED_RAND_INDEX", "max"
            ),
        )
        .reset_index()
    )

    size_summary = (
        runs_df.groupby("K")
        .agg(
            MEAN_MIN_CLUSTER_PCT=(
                "MIN_CLUSTER_PERCENTAGE", "mean"
            ),
            LOWEST_MIN_CLUSTER_PCT=(
                "MIN_CLUSTER_PERCENTAGE", "min"
            ),
            HIGHEST_MIN_CLUSTER_PCT=(
                "MIN_CLUSTER_PERCENTAGE", "max"
            ),
        )
        .reset_index()
    )

    summary_df = summary_df.merge(
        size_summary,
        on="K"
    )

    return runs_df, pairs_df, summary_df


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading electrofacies dataset...")
    df = load_data()

    print(f"Valid samples: {len(df):,}")
    print("Starting model stability analysis...")

    runs_df, pairs_df, summary_df = (
        run_stability_analysis(df)
    )

    runs_path = OUTPUT_DIR / "model_stability_runs.csv"
    pairs_path = OUTPUT_DIR / "model_stability_pairwise.csv"
    summary_path = OUTPUT_DIR / "model_stability_summary.csv"

    runs_df.to_csv(runs_path, index=False)
    pairs_df.to_csv(pairs_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\nMODEL STABILITY SUMMARY")
    print("-" * 70)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nSaved outputs:")
    print(runs_path)
    print(pairs_path)
    print(summary_path)


if __name__ == "__main__":
    main()
