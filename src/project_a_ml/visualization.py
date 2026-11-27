
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = (
    PROJECT_ROOT
    / "data"
    / "project_a_ml"
    / "outputs"
    / "metrics"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "data"
    / "project_a_ml"
    / "outputs"
    / "figures"
)

PROFILE_FILE = (
    METRICS_DIR
    / "cluster_optimization_profiles.csv"
)

FEATURES = [
    "GR_MEAN",
    "RHOB_MEAN",
    "NPHI_MEAN"
]


def main():
    if not PROFILE_FILE.exists():
        raise FileNotFoundError(
            f"Profile file not found: {PROFILE_FILE}"
        )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    profiles = pd.read_csv(PROFILE_FILE)

    for feature in FEATURES:
        fig, ax = plt.subplots(figsize=(11, 6))

        for k in sorted(profiles["K"].unique()):
            subset = profiles[
                profiles["K"] == k
            ].sort_values("CLUSTER")

            ax.plot(
                subset["CLUSTER"],
                subset[feature],
                marker="o",
                label=f"k={k}"
            )

        ax.set_title(
            f"{feature.replace('_MEAN', '')} Mean "
            "Across Cluster Configurations"
        )

        ax.set_xlabel("Cluster ID")
        ax.set_ylabel(feature.replace("_MEAN", ""))
        ax.legend(title="Cluster count")
        ax.grid(alpha=0.3)

        fig.tight_layout()

        output_file = (
            FIGURES_DIR
            / f"{feature.lower()}_cluster_comparison.png"
        )

        fig.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Saved: {output_file}")

    print("\nCluster profile visualizations completed.")


if __name__ == "__main__":
    main()
