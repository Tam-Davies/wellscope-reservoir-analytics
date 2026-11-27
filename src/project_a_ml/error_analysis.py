
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1. PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT
    / "data/project_a_ml/outputs/metrics/mlp_oof_predictions.csv"
)

METRICS_DIR = (
    ROOT / "data/project_a_ml/outputs/metrics"
)

FIGURES_DIR = (
    ROOT / "data/project_a_ml/outputs/figures"
)

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. CONFIGURATION
# =========================================================

FEATURES = ["GR", "RHOB", "NPHI"]

MAX_DEPTH_GAP = 1.0

CLASSES = [0, 1, 2, 3]


# =========================================================
# 3. LOAD DATA
# =========================================================

print("\nLoading MLP out-of-fold predictions...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Prediction file not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "WELL",
    "DEPTH",
    *FEATURES,
    "KMEANS_CLUSTER",
    "MLP_PREDICTION",
    "MATCH",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Convert numeric columns.
numeric_columns = [
    "DEPTH",
    *FEATURES,
    "KMEANS_CLUSTER",
    "MLP_PREDICTION",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Normalize MATCH values.
if df["MATCH"].dtype != bool:
    df["MATCH"] = (
        df["MATCH"]
        .astype(str)
        .str.lower()
        .map({
            "true": True,
            "false": False
        })
    )

df = df.dropna(
    subset=required_columns
).copy()

df["KMEANS_CLUSTER"] = (
    df["KMEANS_CLUSTER"].astype(int)
)

df["MLP_PREDICTION"] = (
    df["MLP_PREDICTION"].astype(int)
)

df = df.sort_values(
    ["WELL", "DEPTH"]
).reset_index(drop=True)

print(f"Total samples: {len(df):,}")


# =========================================================
# 4. CREATE ERROR TYPE IN MAIN DATAFRAME
# =========================================================

# IMPORTANT:
# ERROR_TYPE must exist in df before extracting errors
# because the interval analysis uses the main dataframe.

df["ERROR_TYPE"] = (
    df["KMEANS_CLUSTER"].astype(str)
    + "_TO_"
    + df["MLP_PREDICTION"].astype(str)
)

# Extract misclassified samples.
errors = df.loc[
    ~df["MATCH"]
].copy()

print(
    f"Misclassified samples: {len(errors):,}"
)

if errors.empty:
    print("No misclassified samples found.")
    raise SystemExit(0)


# =========================================================
# 5. SAVE MISCLASSIFIED SAMPLES
# =========================================================

error_columns = [
    "WELL",
    "DEPTH",
    "GR",
    "RHOB",
    "NPHI",
    "KMEANS_CLUSTER",
    "MLP_PREDICTION",
    "ERROR_TYPE",
]

errors[error_columns].to_csv(
    METRICS_DIR / "mlp_misclassified_samples.csv",
    index=False
)


# =========================================================
# 6. ERROR ANALYSIS BY WELL
# =========================================================

well_summary = (
    df.groupby("WELL")
    .agg(
        TOTAL_SAMPLES=("MATCH", "size"),
        CORRECT_SAMPLES=("MATCH", "sum"),
        ERROR_SAMPLES=("MATCH", lambda x: (~x).sum())
    )
    .reset_index()
)

well_summary["ERROR_PERCENTAGE"] = (
    well_summary["ERROR_SAMPLES"]
    / well_summary["TOTAL_SAMPLES"]
    * 100
)

well_summary["ACCURACY"] = (
    well_summary["CORRECT_SAMPLES"]
    / well_summary["TOTAL_SAMPLES"]
    * 100
)

well_summary.to_csv(
    METRICS_DIR / "mlp_errors_by_well.csv",
    index=False
)


# =========================================================
# 7. ERROR ANALYSIS BY TRUE CLASS
# =========================================================

class_summary = (
    df.groupby("KMEANS_CLUSTER")
    .agg(
        TOTAL_SAMPLES=("MATCH", "size"),
        CORRECT_SAMPLES=("MATCH", "sum"),
        ERROR_SAMPLES=("MATCH", lambda x: (~x).sum())
    )
    .reset_index()
)

class_summary["ERROR_PERCENTAGE"] = (
    class_summary["ERROR_SAMPLES"]
    / class_summary["TOTAL_SAMPLES"]
    * 100
)

class_summary["RECALL"] = (
    class_summary["CORRECT_SAMPLES"]
    / class_summary["TOTAL_SAMPLES"]
    * 100
)

class_summary.to_csv(
    METRICS_DIR / "mlp_errors_by_class.csv",
    index=False
)


# =========================================================
# 8. ERROR TYPE ANALYSIS
# =========================================================

error_type_summary = (
    errors.groupby("ERROR_TYPE")
    .agg(
        ERROR_COUNT=("ERROR_TYPE", "size"),
        AFFECTED_WELLS=("WELL", "nunique")
    )
    .reset_index()
    .sort_values(
        "ERROR_COUNT",
        ascending=False
    )
)

error_type_summary.to_csv(
    METRICS_DIR / "mlp_error_type_summary.csv",
    index=False
)


# =========================================================
# 9. DEPTH INTERVAL ANALYSIS
# =========================================================

print("\nAnalysing depth intervals...")

interval_records = []

for well, well_df in df.groupby("WELL"):

    well_df = well_df.sort_values(
        "DEPTH"
    ).copy()

    # Calculate the difference between consecutive depths.
    well_df["DEPTH_GAP"] = (
        well_df["DEPTH"].diff()
    )

    # Start a new segment whenever depth continuity
    # exceeds the configured gap.
    well_df["SEGMENT"] = (
        well_df["DEPTH_GAP"] > MAX_DEPTH_GAP
    ).cumsum()

    for segment_id, segment in well_df.groupby(
        "SEGMENT"
    ):

        # Select only errors within the continuous segment.
        segment_errors = segment.loc[
            ~segment["MATCH"]
        ].copy()

        if segment_errors.empty:
            continue

        interval_records.append({
            "WELL": well,
            "SEGMENT": int(segment_id),
            "START_DEPTH": float(
                segment_errors["DEPTH"].min()
            ),
            "END_DEPTH": float(
                segment_errors["DEPTH"].max()
            ),
            "ERROR_SAMPLES": len(
                segment_errors
            ),
            "ERROR_TYPES": ", ".join(
                sorted(
                    segment_errors[
                        "ERROR_TYPE"
                    ].unique()
                )
            )
        })


intervals = pd.DataFrame(
    interval_records
)

if not intervals.empty:

    intervals["DEPTH_SPAN"] = (
        intervals["END_DEPTH"]
        - intervals["START_DEPTH"]
    )

    intervals = intervals.sort_values(
        ["WELL", "START_DEPTH"]
    ).reset_index(drop=True)

intervals.to_csv(
    METRICS_DIR / "mlp_error_intervals.csv",
    index=False
)


# =========================================================
# 10. VISUALIZATION: ERRORS BY WELL
# =========================================================

plt.figure(figsize=(10, 6))

plt.bar(
    well_summary["WELL"],
    well_summary["ERROR_SAMPLES"]
)

plt.title(
    "MLP Misclassification Count by Well"
)

plt.xlabel("Well")
plt.ylabel("Misclassified Samples")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "mlp_errors_by_well.png",
    dpi=300
)

plt.close()


# =========================================================
# 11. VISUALIZATION: ERRORS BY CLASS
# =========================================================

plt.figure(figsize=(9, 6))

plt.bar(
    class_summary["KMEANS_CLUSTER"].astype(str),
    class_summary["ERROR_SAMPLES"]
)

plt.title(
    "MLP Misclassification Count by True Class"
)

plt.xlabel("K-Means Cluster")
plt.ylabel("Misclassified Samples")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "mlp_errors_by_class.png",
    dpi=300
)

plt.close()


# =========================================================
# 12. VISUALIZATION: ERROR DEPTH DISTRIBUTION
# =========================================================

wells = sorted(
    errors["WELL"].unique()
)

fig, axes = plt.subplots(
    len(wells),
    1,
    figsize=(12, max(4, len(wells) * 2.5)),
    squeeze=False
)

for ax, well in zip(
    axes.flatten(),
    wells
):

    well_errors = errors.loc[
        errors["WELL"] == well
    ]

    ax.scatter(
        well_errors["DEPTH"],
        well_errors["KMEANS_CLUSTER"]
    )

    ax.set_title(
        f"{well} - Misclassification Depth Distribution"
    )

    ax.set_xlabel("Depth")
    ax.set_ylabel("True Class")

    ax.set_yticks(CLASSES)
    ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "mlp_error_depth_distribution.png",
    dpi=300
)

plt.close()


# =========================================================
# 13. VISUALIZATION: ERROR TYPES
# =========================================================

plt.figure(figsize=(10, 6))

plt.bar(
    error_type_summary["ERROR_TYPE"],
    error_type_summary["ERROR_COUNT"]
)

plt.title(
    "MLP Classification Error Types"
)

plt.xlabel("True Class to Predicted Class")
plt.ylabel("Error Count")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "mlp_error_types.png",
    dpi=300
)

plt.close()


# =========================================================
# 14. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 65)
print("MLP ERROR ANALYSIS COMPLETED")
print("=" * 65)

print("\nOverall:")
print(f"Total samples: {len(df):,}")
print(f"Correct predictions: {df['MATCH'].sum():,}")
print(f"Misclassified samples: {len(errors):,}")

print(
    f"Error percentage: "
    f"{len(errors) / len(df) * 100:.4f}%"
)

print("\nErrors by well:")
print(
    well_summary.to_string(index=False)
)

print("\nErrors by true class:")
print(
    class_summary.to_string(index=False)
)

print("\nError types:")
print(
    error_type_summary.to_string(index=False)
)

print("\nDetected depth intervals:")
if intervals.empty:
    print("No error intervals found.")
else:
    print(
        intervals.to_string(index=False)
    )


# =========================================================
# 15. OUTPUT FILES
# =========================================================

print("\nMetric files saved:")

for filename in [
    "mlp_misclassified_samples.csv",
    "mlp_errors_by_well.csv",
    "mlp_errors_by_class.csv",
    "mlp_error_type_summary.csv",
    "mlp_error_intervals.csv",
]:
    print(f"  {filename}")


print("\nFigures saved:")

for filename in [
    "mlp_errors_by_well.png",
    "mlp_errors_by_class.png",
    "mlp_error_depth_distribution.png",
    "mlp_error_types.png",
]:
    print(f"  {filename}")

print("\nError analysis finished successfully.")
