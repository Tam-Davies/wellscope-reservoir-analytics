
from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dash import html, dcc


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = (
    PROJECT_ROOT
    / "data"
    / "project_a_ml"
    / "outputs"
    / "metrics"
)


def load_csv(filename):
    file_path = METRICS_DIR / filename

    if not file_path.exists():
        return None

    return pd.read_csv(file_path)


def load_baseline_metrics():
    json_path = METRICS_DIR / "baseline_metrics.json"

    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as file:
            return json.load(file)

    csv_path = METRICS_DIR / "baseline_metrics.csv"

    if csv_path.exists():
        return pd.read_csv(csv_path).iloc[0].to_dict()

    return None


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
                                    "whiteSpace": "nowrap",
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
                                    "whiteSpace": "nowrap",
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
                style={
                    "fontSize": "13px",
                    "color": "#64748b",
                    "marginBottom": "8px",
                },
            ),
            html.H2(
                value,
                style={
                    "fontSize": "26px",
                    "margin": "0",
                },
            ),
            html.P(
                description,
                style={
                    "fontSize": "12px",
                    "color": "#64748b",
                },
            ),
        ],
    )


def section_panel(title, description, content):
    return html.Div(
        className="panel",
        children=[
            html.H3(title),
            html.P(
                description,
                style={"color": "#64748b"},
            ),
            content,
        ],
    )


def empty_state(message):
    return html.Div(
        className="panel",
        children=[html.P(message)],
    )


def create_baseline_section():
    metrics = load_baseline_metrics()

    if metrics is None:
        return empty_state(
            "Baseline metrics are not available. "
            "Run the baseline evaluation script first."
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
                f"{float(metrics['silhouette_score']):.4f}",
                "Higher indicates better separation",
            ),
            metric_card(
                "Davies-Bouldin Index",
                f"{float(metrics['davies_bouldin_score']):.4f}",
                "Lower indicates better separation",
            ),
            metric_card(
                "Calinski-Harabasz",
                f"{float(metrics['calinski_harabasz_score']):,.2f}",
                "Higher indicates stronger cluster structure",
            ),
            metric_card(
                "Samples",
                f"{int(metrics['n_samples']):,}",
                "Complete GR, RHOB and NPHI samples",
            ),
        ],
    )

    configuration = html.Div(
        className="panel",
        children=[
            html.H4("Baseline Model Configuration"),
            html.Ul([
                html.Li(f"Algorithm: {metrics['model']}"),
                html.Li(f"Clusters: {metrics['n_clusters']}"),
                html.Li(f"Features: {metrics['features']}"),
                html.Li(f"Scaler: {metrics['scaler']}"),
                html.Li(f"Random state: {metrics['random_state']}"),
                html.Li(f"Initializations: {metrics['n_init']}"),
                html.Li(
                    "Silhouette sample size: "
                    f"{int(metrics['silhouette_sample_size']):,}"
                ),
            ]),
        ],
    )

    return html.Div([cards, configuration])


def create_optimization_section():
    df = load_csv("cluster_optimization_metrics.csv")

    if df is None:
        return empty_state(
            "Cluster optimization results are unavailable."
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
        title="Cluster Validation Across k=2 to k=8",
        xaxis_title="Number of Clusters (k)",
        yaxis_title="Metric Value",
        template="plotly_white",
        hovermode="x unified",
    )

    fig.update_xaxes(
        tickmode="linear",
        dtick=1,
    )

    return html.Div([
        dcc.Graph(figure=fig, config={"responsive": True}),
        html.H4("Optimization Results"),
        create_html_table(df.round(4)),
    ])


def create_candidate_comparison_section():
    df = load_csv("candidate_model_comparison.csv")

    if df is None:
        return empty_state(
            "Candidate model comparison results are unavailable."
        )

    columns = [
        "K",
        "SILHOUETTE_SCORE",
        "DAVIES_BOULDIN_SCORE",
        "CALINSKI_HARABASZ_SCORE",
        "MEAN_ARI",
        "MIN_ARI",
        "MIN_CLUSTER_PERCENTAGE",
        "AVERAGE_METRIC_RANK",
    ]

    available_columns = [
        column for column in columns if column in df.columns
    ]

    display_df = df[available_columns].copy()

    fig = px.bar(
        display_df,
        x="K",
        y="SILHOUETTE_SCORE",
        title="Candidate Model Silhouette Comparison",
        labels={
            "K": "Number of Clusters",
            "SILHOUETTE_SCORE": "Silhouette Score",
        },
        text_auto=".4f",
    )

    fig.update_layout(
        template="plotly_white",
        xaxis=dict(tickmode="linear", dtick=1),
    )

    return html.Div([
        dcc.Graph(figure=fig, config={"responsive": True}),
        html.H4("Candidate Model Results"),
        create_html_table(display_df),
    ])


def create_stability_section():
    df = load_csv("model_stability_summary.csv")

    if df is None:
        return empty_state(
            "Model stability results are unavailable."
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
        xaxis_title="Number of Clusters (k)",
        yaxis_title="Adjusted Rand Index",
        template="plotly_white",
        yaxis_range=[0, 1.05],
    )

    fig.update_xaxes(
        tickmode="linear",
        dtick=1,
    )

    return html.Div([
        dcc.Graph(figure=fig, config={"responsive": True}),
        html.H4("Stability Summary"),
        create_html_table(df.round(4)),
    ])


def create_project_status():
    return html.Div(
        className="panel",
        children=[
            html.H3("Research Status"),
            html.P(
                "This dashboard presents experimental "
                "electrofacies clustering results."
            ),
            html.Ul([
                html.Li("Baseline model: k=4"),
                html.Li("Statistical benchmark: k=2"),
                html.Li("Experimental alternative: k=5"),
                html.Li(
                    "Geological validation: Not yet completed"
                ),
            ]),
            html.P(
                "Cluster assignments are statistical groupings. "
                "They are not independently validated lithology "
                "or reservoir-quality predictions.",
                style={
                    "color": "#b45309",
                    "fontWeight": "600",
                },
            ),
        ],
    )


def create_ml_research_page():
    return html.Div(
        children=[
            html.H1("ML Research — Reservoir Characterization"),

            html.P(
                "Field-wide electrofacies clustering, "
                "model evaluation and optimization."
            ),

            html.Div(
                className="panel",
                children=[
                    html.H4("Dataset"),
                    html.P("Wells: 5 eligible wells out of 7 loaded"),
                    html.P("Samples: 44,991"),
                    html.P("Features: GR, RHOB and NPHI"),
                    html.P("Method: StandardScaler + K-Means"),
                ],
            ),

            section_panel(
                "Baseline Model Evaluation",
                "Four-cluster baseline model using the documented configuration.",
                create_baseline_section(),
            ),

            section_panel(
                "Cluster Optimization",
                "Comparison of K-Means configurations from two to eight clusters.",
                create_optimization_section(),
            ),

            section_panel(
                "Candidate Model Comparison",
                "Focused comparison of k=2, k=4 and k=5.",
                create_candidate_comparison_section(),
            ),

            section_panel(
                "Model Stability",
                "Agreement between model partitions across five random seeds.",
                create_stability_section(),
            ),

            create_project_status(),
        ],
    )
