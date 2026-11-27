
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT
    / "data/project_a_ml/processed/electrofacies_dataset.csv"
)

KMEANS_PATH = (
    ROOT
    / "data/project_a_ml/outputs/models/baseline_kmeans_pipeline.joblib"
)

OUTPUT_DIR = ROOT / "data/project_a_ml/outputs"
METRICS_DIR = OUTPUT_DIR / "metrics"
MODELS_DIR = OUTPUT_DIR / "models"

FEATURES = ["GR", "RHOB", "NPHI"]
TARGET_CLASSES = [0, 1, 2, 3]

RANDOM_STATE = 42

HIDDEN_LAYER_SIZES = (64, 32)
MAX_ITER = 300


# ---------------------------------------------------------
# OUTPUT DIRECTORIES
# ---------------------------------------------------------

METRICS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

print("\nLoading electrofacies dataset...")

df = pd.read_csv(DATA_PATH)

required_columns = ["WELL"] + FEATURES

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df = df.dropna(subset=required_columns).copy()

X = df[FEATURES].astype(float).to_numpy()
groups = df["WELL"].astype(str).to_numpy()

print(f"Samples: {len(df):,}")
print(f"Wells: {sorted(df['WELL'].unique().tolist())}")
print(f"Features: {FEATURES}")


# ---------------------------------------------------------
# LOAD BASELINE K-MEANS MODEL
# ---------------------------------------------------------

print("\nLoading baseline K-Means pipeline...")

if not KMEANS_PATH.exists():
    raise FileNotFoundError(
        f"Baseline model not found: {KMEANS_PATH}"
    )

kmeans_pipeline = joblib.load(KMEANS_PATH)

# Generate pseudo-labels using the existing baseline.
y = kmeans_pipeline.predict(X)

y = np.asarray(y, dtype=int)

if set(np.unique(y)) != set(TARGET_CLASSES):
    raise ValueError(
        "Expected four K-Means classes (0, 1, 2, 3). "
        f"Found: {np.unique(y).tolist()}"
    )

df["KMEANS_CLUSTER"] = y

print("\nPseudo-label distribution:")
print(
    df["KMEANS_CLUSTER"]
    .value_counts()
    .sort_index()
    .to_string()
)


# ---------------------------------------------------------
# MODEL FACTORY
# ---------------------------------------------------------

def create_model():

    return Pipeline([
        ("scaler", StandardScaler()),

        ("mlp", MLPClassifier(
            hidden_layer_sizes=HIDDEN_LAYER_SIZES,
            activation="relu",
            solver="adam",
            alpha=0.0001,
            batch_size=256,
            learning_rate_init=0.001,
            max_iter=MAX_ITER,
            early_stopping=False,
            random_state=RANDOM_STATE,
            tol=0.0001,
        ))
    ])


# ---------------------------------------------------------
# FIVE-FOLD LEAVE-ONE-WELL-OUT EVALUATION
# ---------------------------------------------------------

print("\nStarting five-fold well-based evaluation...")

unique_wells = np.unique(groups)

if len(unique_wells) != 5:
    raise ValueError(
        "This experiment expects five eligible wells. "
        f"Found {len(unique_wells)}."
    )

group_kfold = GroupKFold(n_splits=5)

oof_predictions = np.full(len(y), -1, dtype=int)

fold_results = []
well_results = []

confusion_total = np.zeros((4, 4), dtype=int)

for fold, (train_idx, test_idx) in enumerate(
    group_kfold.split(X, y, groups),
    start=1
):

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    test_wells = sorted(set(groups[test_idx]))
    train_wells = sorted(set(groups[train_idx]))

    print(f"\nFold {fold}/5")
    print(f"Training wells: {train_wells}")
    print(f"Test wells: {test_wells}")
    print(f"Training samples: {len(train_idx):,}")
    print(f"Test samples: {len(test_idx):,}")

    model = create_model()

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=ConvergenceWarning
        )

        model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    oof_predictions[test_idx] = predictions

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        labels=TARGET_CLASSES,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        labels=TARGET_CLASSES,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        labels=TARGET_CLASSES,
        average="macro",
        zero_division=0
    )

    fold_results.append({
        "FOLD": fold,
        "TEST_WELLS": ", ".join(test_wells),
        "TRAIN_SAMPLES": len(train_idx),
        "TEST_SAMPLES": len(test_idx),
        "ACCURACY": accuracy,
        "MACRO_PRECISION": precision,
        "MACRO_RECALL": recall,
        "MACRO_F1": f1,
    })

    fold_cm = confusion_matrix(
        y_test,
        predictions,
        labels=TARGET_CLASSES
    )

    confusion_total += fold_cm

    for well in test_wells:

        well_mask = groups[test_idx] == well

        well_true = y_test[well_mask]
        well_pred = predictions[well_mask]

        well_results.append({
            "WELL": well,
            "SAMPLES": len(well_true),
            "ACCURACY": accuracy_score(
                well_true,
                well_pred
            ),
            "MACRO_F1": f1_score(
                well_true,
                well_pred,
                labels=TARGET_CLASSES,
                average="macro",
                zero_division=0
            )
        })

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {f1:.4f}")


# ---------------------------------------------------------
# OUT-OF-FOLD VALIDATION METRICS
# ---------------------------------------------------------

if np.any(oof_predictions == -1):
    raise RuntimeError(
        "Some samples did not receive out-of-fold predictions."
    )

overall_accuracy = accuracy_score(y, oof_predictions)

overall_precision = precision_score(
    y,
    oof_predictions,
    labels=TARGET_CLASSES,
    average="macro",
    zero_division=0
)

overall_recall = recall_score(
    y,
    oof_predictions,
    labels=TARGET_CLASSES,
    average="macro",
    zero_division=0
)

overall_f1 = f1_score(
    y,
    oof_predictions,
    labels=TARGET_CLASSES,
    average="macro",
    zero_division=0
)

summary = {
    "experiment": "MLP electrofacies surrogate classifier",
    "target": "K-Means baseline pseudo-labels",
    "samples": int(len(df)),
    "wells": int(len(unique_wells)),
    "features": FEATURES,
    "hidden_layer_sizes": list(HIDDEN_LAYER_SIZES),
    "activation": "relu",
    "solver": "adam",
    "max_iter": MAX_ITER,
    "cross_validation": "5-fold GroupKFold by well",
    "accuracy": float(overall_accuracy),
    "macro_precision": float(overall_precision),
    "macro_recall": float(overall_recall),
    "macro_f1": float(overall_f1),
    "geological_validation": False,
}

print("\n" + "=" * 60)
print("OVERALL OUT-OF-FOLD RESULTS")
print("=" * 60)

for key, value in summary.items():
    print(f"{key}: {value}")


# ---------------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------------

fold_df = pd.DataFrame(fold_results)
well_df = pd.DataFrame(well_results)

confusion_df = pd.DataFrame(
    confusion_total,
    index=[f"TRUE_{c}" for c in TARGET_CLASSES],
    columns=[f"PRED_{c}" for c in TARGET_CLASSES]
)

predictions_df = df[
    ["WELL", "DEPTH", "GR", "RHOB", "NPHI", "KMEANS_CLUSTER"]
].copy()

predictions_df["MLP_PREDICTION"] = oof_predictions

predictions_df["MATCH"] = (
    predictions_df["KMEANS_CLUSTER"]
    == predictions_df["MLP_PREDICTION"]
)

fold_df.to_csv(
    METRICS_DIR / "mlp_fold_metrics.csv",
    index=False
)

well_df.to_csv(
    METRICS_DIR / "mlp_per_well_metrics.csv",
    index=False
)

confusion_df.to_csv(
    METRICS_DIR / "mlp_confusion_matrix.csv"
)

predictions_df.to_csv(
    METRICS_DIR / "mlp_oof_predictions.csv",
    index=False
)

with open(
    METRICS_DIR / "mlp_metrics.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)


# ---------------------------------------------------------
# TRAIN FINAL MODEL ON ALL AVAILABLE SAMPLES
# ---------------------------------------------------------

print("\nTraining final MLP model on all five wells...")

final_model = create_model()

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        category=ConvergenceWarning
    )

    final_model.fit(X, y)

joblib.dump(
    final_model,
    MODELS_DIR / "mlp_electrofacies_pipeline.joblib"
)

print("\nSaved final MLP model.")
print("\nSaved experiment outputs:")
print(METRICS_DIR / "mlp_metrics.json")
print(METRICS_DIR / "mlp_fold_metrics.csv")
print(METRICS_DIR / "mlp_per_well_metrics.csv")
print(METRICS_DIR / "mlp_confusion_matrix.csv")
print(METRICS_DIR / "mlp_oof_predictions.csv")
print(MODELS_DIR / "mlp_electrofacies_pipeline.joblib")

print("\nMLP experiment completed successfully.")
