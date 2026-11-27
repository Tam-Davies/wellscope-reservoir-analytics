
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

    # Preserve original dataset order during model fitting.
    df = pd.read_csv(DATA_FILE)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    model = KMeans(
        n_clusters=K,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )

    df["K5_CLUSTER"] = model.fit_predict(X_scaled)

    # Identify the smallest cluster from this exact fitted model.
    cluster_counts = df["K5_CLUSTER"].value_counts()
    target_cluster = cluster_counts.idxmin()

    expected_count = int(cluster_counts.min())

    print(f"Smallest cluster: {target_cluster}")
    print(f"Expected samples: {expected_count:,}")

    # Sort only after assigning cluster labels.
    df = df.sort_values(
        ["WELL", "DEPTH"]
    ).reset_index(drop=True)

    all_intervals = []

    for well, well_df in df.groupby("WELL"):
        well_df = well_df.copy().reset_index(drop=True)

        depth_steps = well_df["DEPTH"].diff()
        positive_steps = depth_steps[depth_steps > 0]

        median_step = positive_steps.median()

        if pd.isna(median_step):
            continue

        depth_gap = well_df["DEPTH"].diff()

        # Start a new segment whenever cluster membership
        # changes or an unusually large depth gap occurs.
        new_segment = (
            well_df["K5_CLUSTER"].ne(
                well_df["K5_CLUSTER"].shift()
            )
            | depth_gap.gt(1.5 * median_step)
        )

        well_df["SEGMENT_ID"] = new_segment.cumsum()

        target_df = well_df[
            well_df["K5_CLUSTER"] == target_cluster
        ]

        for segment_id, segment in target_df.groupby(
            "SEGMENT_ID"
        ):
            all_intervals.append({
                "WELL": well,
                "SEGMENT_ID": int(segment_id),
                "SAMPLE_COUNT": len(segment),
                "DEPTH_TOP": segment["DEPTH"].min(),
                "DEPTH_BASE": segment["DEPTH"].max(),
                "DEPTH_THICKNESS": (
                    segment["DEPTH"].max()
                    - segment["DEPTH"].min()
                ),
                "GR_MEAN": segment["GR"].mean(),
                "RHOB_MEAN": segment["RHOB"].mean(),
                "NPHI_MEAN": segment["NPHI"].mean(),
            })

    intervals_df = pd.DataFrame(all_intervals)

    actual_count = (
        int(intervals_df["SAMPLE_COUNT"].sum())
        if not intervals_df.empty
        else 0
    )

    print(f"Actual interval samples: {actual_count:,}")

    if actual_count != expected_count:
        raise ValueError(
            "Continuity sample count does not match "
            "the fitted cluster population."
        )

    intervals_df = intervals_df.sort_values(
        ["WELL", "DEPTH_TOP"]
    )

    well_summary = (
        intervals_df.groupby("WELL")
        .agg(
            INTERVAL_COUNT=("SEGMENT_ID", "count"),
            TOTAL_SAMPLES=("SAMPLE_COUNT", "sum"),
            LARGEST_INTERVAL=("SAMPLE_COUNT", "max"),
            MEAN_INTERVAL_SAMPLES=("SAMPLE_COUNT", "mean"),
        )
        .reset_index()
    )

    intervals_df.to_csv(
        OUTPUT_DIR / "k5_small_cluster_intervals.csv",
        index=False
    )

    well_summary.to_csv(
        OUTPUT_DIR / "k5_small_cluster_continuity_summary.csv",
        index=False
    )

    print("\nCONTINUITY SUMMARY BY WELL")
    print(well_summary.to_string(index=False))

    print("\nTotal interval samples:", actual_count)
    print("\nSaved continuity outputs successfully.")


if __name__ == "__main__":
    main()
