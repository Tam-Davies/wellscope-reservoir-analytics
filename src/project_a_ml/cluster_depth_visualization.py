
from pathlib import Path

import matplotlib.pyplot as plt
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
    / "figures"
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

    # Fit using original dataset order for reproducibility.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    model = KMeans(
        n_clusters=K,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )

    df["K5_CLUSTER"] = model.fit_predict(X_scaled)

    target_cluster = (
        df["K5_CLUSTER"].value_counts().idxmin()
    )

    wells = sorted(df["WELL"].unique())

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(wells),
        figsize=(17, 9),
        sharey=False
    )

    for ax, well in zip(axes, wells):
        well_df = df[
            df["WELL"] == well
        ].sort_values("DEPTH")

        ax.scatter(
            well_df["K5_CLUSTER"],
            well_df["DEPTH"],
            s=3,
            alpha=0.12,
            label="Other clusters"
        )

        target_df = well_df[
            well_df["K5_CLUSTER"] == target_cluster
        ]

        ax.scatter(
            target_df["K5_CLUSTER"],
            target_df["DEPTH"],
            s=8,
            alpha=0.8,
            label="Smallest cluster"
        )

        ax.set_title(well)
        ax.set_xticks(range(K))
        ax.set_xlabel("Cluster ID")
        ax.invert_yaxis()
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Depth")

    fig.suptitle(
        "K-Means k=5: Smallest Cluster Distribution Across Wells",
        fontsize=14
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2
    )

    fig.tight_layout(rect=[0, 0.07, 1, 0.94])

    output_file = (
        OUTPUT_DIR
        / "k5_small_cluster_depth_distribution.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Smallest cluster ID: {target_cluster}")
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()
