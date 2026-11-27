
from pathlib import Path

import lasio
import numpy as np
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "project_a" / "raw"

OUTPUT_DIR = PROJECT_ROOT / "data" / "project_a_ml" / "processed"

WELLS = [
    "W-2",
    "W-3",
    "W-5",
    "W-6",
    "W-7",
    "W-11",
    "W-22",
]

REQUIRED_FEATURES = ["GR", "RHOB", "NPHI"]

NULL_VALUE = -999.25


# =========================================================
# CURVE NORMALIZATION
# =========================================================

CURVE_ALIASES = {
    "GR": ["GR", "GAMMA", "GAMMA_RAY"],
    "RHOB": ["RHOB", "RHOZ", "DEN", "DENS"],
    "NPHI": ["NPHI", "NEUT", "TNPH"],
    "ILD": ["ILD", "IL D", "LLD", "RT"],
    "DT": ["DT", "DTC", "AC", "SONIC"],
}


def normalize_curve_name(mnemonic):
    """Map LAS curve mnemonics to standardized names."""

    name = str(mnemonic).strip().upper()

    for standard_name, aliases in CURVE_ALIASES.items():
        if name in aliases:
            return standard_name

    return name


# =========================================================
# LAS LOADING
# =========================================================

def load_las_file(well):
    """Load one LAS file and return a cleaned DataFrame."""

    file_path = RAW_DATA_DIR / f"{well}.las"

    if not file_path.exists():
        raise FileNotFoundError(
            f"LAS file not found: {file_path}"
        )

    las = lasio.read(file_path)

    df = las.df().reset_index()

    # Standardize the depth column.
    depth_column = df.columns[0]
    df = df.rename(columns={depth_column: "DEPTH"})

    # Standardize curve names.
    df.columns = [
        normalize_curve_name(column)
        if column != "DEPTH"
        else "DEPTH"
        for column in df.columns
    ]

    # Remove duplicate curve columns.
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # Convert numeric values.
    for column in df.columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Replace LAS null markers.
    df = df.replace(
        [NULL_VALUE, -999.0, -9999.0],
        np.nan
    )

    # Remove invalid depth records.
    df = df.dropna(subset=["DEPTH"])

    # Sort by measured depth.
    df = df.sort_values("DEPTH").reset_index(drop=True)

    # Add well identifier.
    df.insert(0, "WELL", well)

    return df


# =========================================================
# DATA QUALITY SUMMARY
# =========================================================

def generate_quality_summary(well, df):

    expected_curves = [
        "GR",
        "RHOB",
        "NPHI",
        "ILD",
        "DT",
    ]

    summary = {
        "WELL": well,
        "ROWS": len(df),
        "DEPTH_MIN": df["DEPTH"].min(),
        "DEPTH_MAX": df["DEPTH"].max(),
    }

    for curve in expected_curves:

        if curve in df.columns:
            valid_count = df[curve].notna().sum()

            summary[f"{curve}_VALID_PCT"] = (
                valid_count / len(df) * 100
                if len(df) else np.nan
            )

        else:
            summary[f"{curve}_VALID_PCT"] = np.nan

    return summary


# =========================================================
# FIELD DATA PREPARATION
# =========================================================

def prepare_field_dataset():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_wells = []
    quality_reports = []

    for well in WELLS:

        print(f"Loading {well}...")

        df = load_las_file(well)

        all_wells.append(df)

        quality_reports.append(
            generate_quality_summary(well, df)
        )

    field_df = pd.concat(
        all_wells,
        ignore_index=True
    )

    quality_df = pd.DataFrame(
        quality_reports
    )

    # Save combined field dataset.
    field_path = OUTPUT_DIR / "field_well_logs.csv"

    field_df.to_csv(
        field_path,
        index=False
    )

    # Save curve availability report.
    quality_path = OUTPUT_DIR / "curve_quality_report.csv"

    quality_df.to_csv(
        quality_path,
        index=False
    )

    # Prepare complete-case electrofacies dataset.
    missing_features = [
        feature
        for feature in REQUIRED_FEATURES
        if feature not in field_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required feature columns: {missing_features}"
        )

    electrofacies_df = field_df.dropna(
        subset=REQUIRED_FEATURES
    ).copy()

    electrofacies_path = (
        OUTPUT_DIR / "electrofacies_dataset.csv"
    )

    electrofacies_df.to_csv(
        electrofacies_path,
        index=False
    )

    print("\nDATA PREPARATION COMPLETED")
    print("-" * 45)

    print(f"Total wells: {field_df['WELL'].nunique()}")
    print(f"Total rows: {len(field_df):,}")
    print(
        f"Electrofacies samples: "
        f"{len(electrofacies_df):,}"
    )

    print("\nSamples by well:")

    print(
        electrofacies_df.groupby("WELL").size()
    )

    print("\nSaved files:")
    print(field_path)
    print(quality_path)
    print(electrofacies_path)

    return field_df, electrofacies_df, quality_df


# =========================================================
# EXECUTION
# =========================================================

if __name__ == "__main__":

    prepare_field_dataset()
