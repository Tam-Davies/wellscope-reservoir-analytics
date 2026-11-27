
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dash import html, dcc, Input, Output

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# =========================================================
# PATH CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = (
    PROJECT_ROOT / "data/project_a_ml/outputs/metrics"
)

PROCESSED_DIR = (
    PROJECT_ROOT / "data/project_a_ml/processed"
)

MODEL_DIR = (
    PROJECT_ROOT / "data/project_a_ml/outputs/models"
)

ELECTROFACIES_DATA_PATH = (
    PROCESSED_DIR / "electrofacies_dataset.csv"
)

BASELINE_MODEL_PATH = (
    MODEL_DIR / "baseline_kmeans_pipeline.joblib"
)

MLP_MODEL_PATH = (
    MODEL_DIR / "mlp_electrofacies_model.joblib"
)

MLP_METRICS_PATH = (
    METRICS_DIR / "mlp_evaluation_metrics.json"
)

MLP_REPORT_PATH = (
    METRICS_DIR / "mlp_classification_report.csv"
)

MLP_CONFUSION_PATH = (
    METRICS_DIR / "mlp_confusion_matrix.csv"
)


FEATURES = ["GR", "RHOB", "NPHI"]

RANDOM_STATE = 42

CANDIDATE_MODELS = {
    2: "Statistical Benchmark",
    4: "Baseline Model",
    5: "Experimental Alternative",
}


# =========================================================
# GENERAL UTILITIES
# =========================================================

def find_column(df, candidates):

    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        match = lookup.get(candidate.lower())

        if match is not None:
            return match

    return None


def load_csv(filename):

    path = METRICS_DIR / filename

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


def load_baseline_metrics():

    path = METRICS_DIR / "baseline_metrics.json"

    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as file:
                return json.load(file)
        except Exception:
            pass

    return None


def load_electrofacies_dataset():

    if not ELECTROFACIES_DATA_PATH.exists():
        return None

    try:
        return pd.read_csv(ELECTROFACIES_DATA_PATH)
    except Exception:
        return None


def empty_state(message):

    return html.Div(
        className="panel",
        children=[html.P(message)]
    )


def metric_card(title, value, description):

    return html.Div(
        className="panel",
        style={
            "flex": "1",
            "minWidth": "180px",
            "margin": "5px",
        },
        children=[
            html.P(
                title,
                style={"color": "#64748b"}
            ),
            html.H2(
                value,
                style={"fontSize": "26px"}
            ),
            html.P(
                description,
                style={
                    "fontSize": "12px",
                    "color": "#64748b",
                }
            ),
        ],
    )


def create_html_table(df, decimals=4):

    display_df = df.copy()

    for column in display_df.columns:

        if pd.api.types.is_float_dtype(display_df[column]):

            display_df[column] = display_df[column].map(
                lambda value: (
                    f"{value:,.{decimals}f}"
                    if pd.notna(value)
                    else "—"
                )
            )

    return html.Div(
        style={"overflowX": "auto"},
        children=[
            html.Table(
                [
                    html.Thead(
                        html.Tr([
                            html.Th(
                                str(column),
                                style={
                                    "padding": "10px",
                                    "textAlign": "left",
                                    "borderBottom": "1px solid #cbd5e1",
                                },
                            )
                            for column in display_df.columns
                        ])
                    ),

                    html.Tbody([
                        html.Tr([
                            html.Td(
                                str(value),
                                style={
                                    "padding": "10px",
                                    "borderBottom": "1px solid #e2e8f0",
                                },
                            )
                            for value in row
                        ])
                        for row in display_df.itertuples(
                            index=False,
                            name=None
                        )
                    ]),
                ],
                style={
                    "width": "100%",
                    "borderCollapse": "collapse",
                    "fontSize": "13px",
                },
            )
        ],
    )


def section_panel(title, description, content):

    return html.Div(
        className="panel",
        children=[
            html.H3(title),

            html.P(
                description,
                style={"color": "#64748b"}
            ),

            content,
        ],
    )


# =========================================================
# MLP TRAINING PIPELINE
# =========================================================

def mlp_artifacts_are_current():

    required = [
        MLP_MODEL_PATH,
        MLP_METRICS_PATH,
        MLP_REPORT_PATH,
        MLP_CONFUSION_PATH,
    ]

    if not all(path.exists() for path in required):
        return False

    try:
        latest_source = max(
            ELECTROFACIES_DATA_PATH.stat().st_mtime,
            BASELINE_MODEL_PATH.stat().st_mtime,
        )

        earliest_artifact = min(
            path.stat().st_mtime
            for path in required
        )

        return earliest_artifact >= latest_source

    except OSError:
        return False


def train_mlp_model(force=False):

    """
    Train an MLP to reproduce the reference labels generated
    by the saved four-cluster K-Means pipeline.

    The reported scores measure agreement with K-Means labels,
    not independently verified geological facies.
    """

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not ELECTROFACIES_DATA_PATH.exists():
        return {
            "success": False,
            "message": "Electrofacies dataset not found.",
        }

    if not BASELINE_MODEL_PATH.exists():
        return {
            "success": False,
            "message": "Saved K-Means baseline model not found.",
        }

    if not force and mlp_artifacts_are_current():

        return {
            "success": True,
            "message": "Existing MLP training results loaded.",
            "cached": True,
        }

    try:

        df = pd.read_csv(ELECTROFACIES_DATA_PATH)

        missing = [
            feature
            for feature in FEATURES
            if feature not in df.columns
        ]

        if missing:
            return {
                "success": False,
                "message": (
                    "Missing model features: "
                    + ", ".join(missing)
                ),
            }

        well_column = find_column(
            df,
            ["well_name", "well", "WELL", "WELL_NAME"]
        )

        depth_column = find_column(
            df,
            ["DEPTH", "DEPT", "depth", "measured_depth"]
        )

        data = df.copy()

        for feature in FEATURES:
            data[feature] = pd.to_numeric(
                data[feature],
                errors="coerce"
            )

        data = data.dropna(subset=FEATURES).copy()

        if len(data) < 50:
            return {
                "success": False,
                "message": "Insufficient complete samples for MLP training.",
            }

        X = data[FEATURES]

        # Generate reference labels from the established baseline.
        baseline = joblib.load(BASELINE_MODEL_PATH)

        y = baseline.predict(X)

        # Train/test split: held-out samples are not used to fit the MLP.
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        mlp_pipeline = Pipeline([
            ("scaler", StandardScaler()),

            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    alpha=0.0001,
                    batch_size=256,
                    learning_rate_init=0.001,
                    max_iter=300,
                    early_stopping=True,
                    validation_fraction=0.10,
                    n_iter_no_change=20,
                    random_state=RANDOM_STATE,
                    verbose=False,
                ),
            ),
        ])

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            mlp_pipeline.fit(X_train, y_train)

        predictions = mlp_pipeline.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        labels = sorted(
            np.unique(
                np.concatenate([y_test, predictions])
            ).tolist()
        )

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=labels,
        )

        report = classification_report(
            y_test,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0,
        )

        report_df = pd.DataFrame(report).transpose()

        confusion_df = pd.DataFrame(
            cm,
            index=[f"Actual {label}" for label in labels],
            columns=[f"Predicted {label}" for label in labels],
        )

        mlp_info = {
            "success": True,
            "experiment": "MLP pseudo-label reproduction",
            "reference_model": "Four-cluster K-Means",
            "features": FEATURES,
            "total_samples": int(len(data)),
            "training_samples": int(len(X_train)),
            "testing_samples": int(len(X_test)),
            "n_classes": int(len(labels)),
            "accuracy": float(accuracy),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
            "f1_macro": float(f1),
            "iterations": int(
                mlp_pipeline.named_steps["mlp"].n_iter_
            ),
            "converged": bool(
                mlp_pipeline.named_steps["mlp"].n_iter_
                < mlp_pipeline.named_steps["mlp"].max_iter
            ),
            "random_state": RANDOM_STATE,
            "hidden_layers": [64, 32],
            "max_iterations": 300,
            "warning_messages": [
                str(item.message)
                for item in caught
            ],
            "interpretation": (
                "Held-out agreement with K-Means reference labels. "
                "Not independent geological validation."
            ),
        }

        # Save model and evaluation artifacts.
        joblib.dump(
            mlp_pipeline,
            MLP_MODEL_PATH
        )

        with open(
            MLP_METRICS_PATH,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                mlp_info,
                file,
                indent=4
            )

        report_df.to_csv(MLP_REPORT_PATH)

        confusion_df.to_csv(MLP_CONFUSION_PATH)

        return {
            "success": True,
            "message": "MLP training completed successfully.",
            "cached": False,
        }

    except Exception as error:

        return {
            "success": False,
            "message": f"MLP training failed: {error}",
        }


# =========================================================
# BASELINE EVALUATION
# =========================================================

def create_baseline_section():

    metrics = load_baseline_metrics()

    if metrics is None:
        return empty_state(
            "Baseline metrics are unavailable."
        )

    cards = html.Div(
        style={
            "display": "flex",
            "flexWrap": "wrap",
            "margin": "-5px",
        },
        children=[
            metric_card(
                "Silhouette Score",
                f"{metrics['silhouette_score']:.4f}",
                "Higher indicates better separation",
            ),

            metric_card(
                "Davies-Bouldin",
                f"{metrics['davies_bouldin_score']:.4f}",
                "Lower indicates better separation",
            ),

            metric_card(
                "Calinski-Harabasz",
                f"{metrics['calinski_harabasz_score']:,.2f}",
                "Higher indicates stronger cluster structure",
            ),

            metric_card(
                "Samples",
                f"{metrics['n_samples']:,}",
                "Complete feature records",
            ),
        ],
    )

    configuration = html.Div([
        html.H4("Baseline Configuration"),

        html.Ul([
            html.Li(f"Algorithm: {metrics['model']}"),
            html.Li(f"Clusters: {metrics['n_clusters']}"),
            html.Li(f"Features: {metrics['features']}"),
            html.Li(f"Scaler: {metrics['scaler']}"),
            html.Li(f"Random state: {metrics['random_state']}"),
            html.Li(f"Initializations: {metrics['n_init']}"),
        ]),
    ])

    return html.Div([cards, configuration])


# =========================================================
# CLUSTER OPTIMIZATION
# =========================================================

def create_optimization_section():

    df = load_csv("cluster_optimization_metrics.csv")

    if df is None:
        return empty_state(
            "Cluster optimization results are unavailable."
        )

    required = [
        "K",
        "SILHOUETTE_SCORE",
        "DAVIES_BOULDIN_SCORE",
    ]

    if not all(column in df.columns for column in required):
        return empty_state(
            "Unexpected optimization CSV column names."
        )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["K"],
            y=df["SILHOUETTE_SCORE"],
            mode="lines+markers",
            name="Silhouette",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["K"],
            y=df["DAVIES_BOULDIN_SCORE"],
            mode="lines+markers",
            name="Davies-Bouldin",
        )
    )

    fig.update_layout(
        title="Cluster Optimization",
        xaxis_title="Number of Clusters",
        yaxis_title="Metric Value",
        template="plotly_white",
        hovermode="x unified",
    )

    fig.update_xaxes(
        tickmode="linear",
        dtick=1
    )

    return html.Div([
        dcc.Graph(figure=fig),
        create_html_table(df.round(4)),
    ])


# =========================================================
# CANDIDATE MODEL COMPARISON
# =========================================================

def create_candidate_comparison_section():

    df = load_csv("candidate_model_comparison.csv")

    if df is None:
        return empty_state(
            "Candidate model comparison results unavailable."
        )

    return html.Div([
        dcc.Checklist(
            id="candidate-model-selector",
            options=[
                {
                    "label": f" k={k} — {label}",
                    "value": str(k),
                }
                for k, label in CANDIDATE_MODELS.items()
            ],
            value=["2", "4", "5"],
            inline=True,
        ),

        dcc.Graph(
            id="candidate-model-comparison-chart"
        ),

        html.Div(
            id="candidate-model-comparison-table"
        ),
    ])


def register_ml_research_callbacks(app):

    @app.callback(
        Output("candidate-model-comparison-chart", "figure"),
        Output("candidate-model-comparison-table", "children"),
        Input("candidate-model-selector", "value"),
    )
    def update_candidate_comparison(selected_models):

        df = load_csv("candidate_model_comparison.csv")

        if df is None or not selected_models:
            return (
                px.bar(title="No candidate models selected"),
                html.P("Select candidate models to compare."),
            )

        selected_k = [
            int(value)
            for value in selected_models
        ]

        filtered = df[df["K"].isin(selected_k)].copy()

        if filtered.empty:
            return (
                px.bar(title="No matching results"),
                html.P("No matching models found."),
            )

        fig = go.Figure()

        for column, label in [
            ("SILHOUETTE_SCORE", "Silhouette"),
            ("MEAN_ARI", "Mean ARI"),
        ]:

            if column in filtered.columns:

                fig.add_trace(
                    go.Bar(
                        x=filtered["K"],
                        y=filtered[column],
                        name=label,
                    )
                )

        fig.update_layout(
            title="Candidate Model Comparison",
            xaxis_title="Number of Clusters",
            yaxis_title="Score",
            barmode="group",
            template="plotly_white",
        )

        columns = [
            column
            for column in [
                "K",
                "SILHOUETTE_SCORE",
                "DAVIES_BOULDIN_SCORE",
                "CALINSKI_HARABASZ_SCORE",
                "MEAN_ARI",
                "MIN_ARI",
                "MIN_CLUSTER_PERCENTAGE",
                "AVERAGE_METRIC_RANK",
            ]
            if column in filtered.columns
        ]

        return (
            fig,
            create_html_table(filtered[columns].round(4)),
        )


# =========================================================
# MODEL STABILITY
# =========================================================

def create_stability_section():

    df = load_csv("model_stability_summary.csv")

    if df is None:
        return empty_state(
            "Model stability results unavailable."
        )

    required = ["K", "MEAN_ARI", "STD_ARI"]

    if not all(column in df.columns for column in required):
        return empty_state(
            "Unexpected stability CSV column names."
        )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=df["K"],
            y=df["MEAN_ARI"],
            name="Mean ARI",
            error_y={
                "type": "data",
                "array": df["STD_ARI"].fillna(0),
                "visible": True,
            },
        )
    )

    fig.update_layout(
        title="Model Stability Across Random Initializations",
        xaxis_title="Number of Clusters",
        yaxis_title="Adjusted Rand Index",
        yaxis_range=[0, 1.05],
        template="plotly_white",
    )

    return html.Div([
        dcc.Graph(figure=fig),
        create_html_table(df.round(4)),
    ])


# =========================================================
# DEPTH-INDEXED ELECTROFACIES PREDICTIONS
# =========================================================

def create_prediction_section():

    df = load_electrofacies_dataset()

    if df is None:
        return empty_state(
            "Electrofacies dataset unavailable."
        )

    well_column = find_column(
        df,
        ["well_name", "well", "WELL", "WELL_NAME"]
    )

    if well_column is None:
        return empty_state(
            "Well identifier column unavailable."
        )

    wells = sorted(
        df[well_column].dropna().astype(str).unique()
    )

    if not wells:
        return empty_state("No wells available.")

    return html.Div([
        html.Label("Select Well"),

        dcc.Dropdown(
            id="prediction-well-filter",
            options=[
                {"label": well, "value": well}
                for well in wells
            ],
            value=wells[0],
            clearable=False,
        ),

        dcc.Graph(
            id="electrofacies-prediction-chart"
        ),

        html.Div(
            id="prediction-status"
        ),

        html.P(
            "Assignments are generated by the saved k=4 baseline. "
            "They are not independently validated lithology.",
            style={
                "color": "#b45309",
                "fontWeight": "600",
            },
        ),
    ])


def register_prediction_callbacks(app):

    @app.callback(
        Output("electrofacies-prediction-chart", "figure"),
        Output("prediction-status", "children"),
        Input("prediction-well-filter", "value"),
    )
    def update_prediction_chart(selected_well):

        if not selected_well:
            return (
                px.scatter(title="Select a well"),
                "No well selected.",
            )

        if not BASELINE_MODEL_PATH.exists():
            return (
                px.scatter(title="Baseline model unavailable"),
                "Saved baseline pipeline not found.",
            )

        df = load_electrofacies_dataset()

        if df is None:
            return (
                px.scatter(title="Dataset unavailable"),
                "Electrofacies dataset not found.",
            )

        well_column = find_column(
            df,
            ["well_name", "well", "WELL", "WELL_NAME"]
        )

        depth_column = find_column(
            df,
            ["DEPTH", "DEPT", "depth", "measured_depth"]
        )

        if well_column is None or depth_column is None:
            return (
                px.scatter(title="Required columns missing"),
                "Well or depth column unavailable.",
            )

        well_df = df[
            df[well_column].astype(str) == str(selected_well)
        ].copy()

        for feature in FEATURES:
            if feature in well_df.columns:
                well_df[feature] = pd.to_numeric(
                    well_df[feature],
                    errors="coerce"
                )

        well_df[depth_column] = pd.to_numeric(
            well_df[depth_column],
            errors="coerce"
        )

        well_df = well_df.dropna(
            subset=[depth_column] + FEATURES
        )

        if well_df.empty:
            return (
                px.scatter(title="No complete records"),
                "No complete feature and depth records.",
            )

        try:

            model = joblib.load(BASELINE_MODEL_PATH)

            well_df["Predicted_Cluster"] = model.predict(
                well_df[FEATURES]
            ).astype(str)

            well_df = well_df.sort_values(depth_column)

            fig = px.scatter(
                well_df,
                x="Predicted_Cluster",
                y=depth_column,
                color="Predicted_Cluster",
                hover_data=FEATURES,
                title=f"Baseline Electrofacies — {selected_well}",
            )

            fig.update_yaxes(autorange="reversed")

            fig.update_layout(
                height=750,
                template="plotly_white",
            )

            return (
                fig,
                f"{len(well_df):,} complete samples plotted.",
            )

        except Exception as error:

            return (
                px.scatter(title="Prediction error"),
                str(error),
            )


# =========================================================
# NEURAL NETWORK RESULTS
# =========================================================

def create_neural_network_section():

    # Train automatically if artifacts are missing or outdated.
    result = train_mlp_model()

    if not result["success"]:

        return html.Div([
            html.P(
                result["message"],
                style={
                    "color": "#b45309",
                    "fontWeight": "600",
                },
            ),

            html.P(
                "Check that the electrofacies dataset and saved "
                "baseline pipeline exist in the expected directories."
            ),
        ])

    try:

        with open(
            MLP_METRICS_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            metrics = json.load(file)

        report = pd.read_csv(
            MLP_REPORT_PATH,
            index_col=0
        )

        confusion = pd.read_csv(
            MLP_CONFUSION_PATH,
            index_col=0
        )

    except Exception as error:

        return html.P(
            f"Could not load MLP evaluation results: {error}"
        )

    cards = html.Div(
        style={
            "display": "flex",
            "flexWrap": "wrap",
            "margin": "-5px",
        },
        children=[
            metric_card(
                "Accuracy",
                f"{metrics['accuracy']:.4f}",
                "Held-out agreement with K-Means labels",
            ),

            metric_card(
                "Precision",
                f"{metrics['precision_macro']:.4f}",
                "Macro average",
            ),

            metric_card(
                "Recall",
                f"{metrics['recall_macro']:.4f}",
                "Macro average",
            ),

            metric_card(
                "F1 Score",
                f"{metrics['f1_macro']:.4f}",
                "Macro average",
            ),
        ],
    )

    confusion_fig = px.imshow(
        confusion.values,
        x=confusion.columns,
        y=confusion.index,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        title="MLP Confusion Matrix",
        labels={
            "x": "Predicted Cluster",
            "y": "Reference Cluster",
            "color": "Samples",
        },
    )

    training_details = html.Div([
        html.H4("Training Configuration"),

        html.Ul([
            html.Li("Model: Multilayer Perceptron"),
            html.Li("Hidden layers: 64 and 32 neurons"),
            html.Li("Activation: ReLU"),
            html.Li("Optimizer: Adam"),
            html.Li("Input features: GR, RHOB, NPHI"),
            html.Li("Reference labels: k=4 K-Means"),
            html.Li("Train/test split: 80/20"),
            html.Li(
                f"Training samples: {metrics['training_samples']:,}"
            ),
            html.Li(
                f"Test samples: {metrics['testing_samples']:,}"
            ),
            html.Li(
                f"Training iterations: {metrics['iterations']}"
            ),
            html.Li(
                f"Converged before iteration limit: "
                f"{metrics['converged']}"
            ),
        ]),
    ])

    warning_messages = metrics.get("warning_messages", [])

    warning_section = html.Div()

    if warning_messages:
        warning_section = html.Div([
            html.H4("Training Warnings"),

            html.Ul([
                html.Li(message)
                for message in warning_messages
            ]),
        ])

    return html.Div([
        html.P(
            result["message"],
            style={"color": "#15803d"}
        ),

        cards,

        dcc.Graph(
            figure=confusion_fig
        ),

        html.H4("Classification Report"),

        create_html_table(report.round(4)),

        training_details,

        warning_section,

        html.P(
            "Interpretation: these metrics measure how well the "
            "MLP reproduces the reference K-Means assignments "
            "on held-out samples. They do not measure agreement "
            "with independently verified geological facies.",
            style={
                "color": "#b45309",
                "fontWeight": "600",
            },
        ),
    ])


# =========================================================
# RESEARCH STATUS
# =========================================================

def create_project_status():

    return html.Div(
        className="panel",
        children=[
            html.H3("Research Status"),

            html.P(
                "Field-wide unsupervised electrofacies modelling "
                "and neural-network label reproduction."
            ),

            html.Ul([
                html.Li("Baseline: k=4 K-Means"),
                html.Li("Statistical benchmark: k=2"),
                html.Li("Experimental alternative: k=5"),
                html.Li("MLP: trained against k=4 reference labels"),
                html.Li("Independent geological validation: pending"),
            ]),

            html.P(
                "The MLP is a second modelling approach, not "
                "independent geological ground truth.",
                style={
                    "color": "#b45309",
                    "fontWeight": "600",
                },
            ),
        ],
    )


# =========================================================
# MAIN PAGE
# =========================================================

def create_ml_research_page():

    return html.Div([
        html.H1(
            "ML Research — Reservoir Characterization"
        ),

        html.P(
            "Field-wide electrofacies modelling, "
            "model comparison and neural network experiments."
        ),

        section_panel(
            "Baseline Model Evaluation",
            "Four-cluster K-Means baseline.",
            create_baseline_section(),
        ),

        section_panel(
            "Cluster Optimization",
            "Comparison of candidate cluster counts.",
            create_optimization_section(),
        ),

        section_panel(
            "Candidate Model Comparison",
            "Interactive comparison of k=2, k=4 and k=5.",
            create_candidate_comparison_section(),
        ),

        section_panel(
            "Model Stability",
            "Agreement across random initializations.",
            create_stability_section(),
        ),

        section_panel(
            "Electrofacies Prediction Explorer",
            "Depth-indexed assignments from the baseline model.",
            create_prediction_section(),
        ),

        # The section content is deliberately not wrapped in
        # another panel: this prevents the duplicated nested card.
        section_panel(
            "Neural Network Experiment",
            "MLP classification using K-Means-generated reference labels.",
            create_neural_network_section(),
        ),

        create_project_status(),
    ])
