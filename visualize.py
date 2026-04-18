"""
Interactive visualization — plotly scatter map colored by entropy.
Click a point to see its KNN neighbors highlighted.
"""

import numpy as np
import plotly.graph_objects as go


def build_figure(
    coords_2d: np.ndarray,
    sentences: list[str],
    labels: list[str],
    entropies: np.ndarray,
    knn_indices: np.ndarray,
    knn_edges: list[tuple[int, int]] | None = None,
) -> go.Figure:
    """
    Build an interactive plotly figure:
      - Each point = one sentence
      - Color = entropy (blue=low/stable, red=high/chaotic)
      - Hover shows sentence + label + entropy
      - KNN edges drawn as faint lines
    """

    x = coords_2d[:, 0]
    y = coords_2d[:, 1]

    # Hover text
    hover = [
        f"<b>{label}</b><br>{sent[:80]}<br>entropy: {ent:.3f}"
        for sent, label, ent in zip(sentences, labels, entropies)
    ]

    # ── KNN edge traces (faint lines) ──────────────────────────────
    edge_x, edge_y = [], []
    if knn_edges is not None:
        for src, tgt in knn_edges:
            edge_x += [x[src], x[tgt], None]
            edge_y += [y[src], y[tgt], None]

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        xaxis="x",
        yaxis="y",
        line=dict(width=0.35, color="rgba(130,130,130,0.20)"),
        hoverinfo="none",
        showlegend=False,
        name="",
    )

    # ── Main scatter (colored by entropy) ──────────────────────────
    scatter = go.Scatter(
        x=x.tolist(),
        y=y.tolist(),
        mode="markers",
        xaxis="x",
        yaxis="y",
        marker=dict(
            size=8,
            color=entropies.tolist(),
            colorscale="RdBu_r",  # blue=low, red=high
            colorbar=dict(
                title="Entropy",
                thickness=16,
                len=0.86,
                y=0.5,
                yanchor="middle",
                x=1.02,
                xanchor="left",
            ),
            line=dict(width=0.5, color="white"),
            opacity=0.9,
        ),
        text=hover,
        hoverinfo="text",
        customdata=np.stack([np.arange(len(sentences)), entropies], axis=-1),
        showlegend=False,
        name="",
    )

    fig = go.Figure(data=[edge_trace, scatter])

    fig.update_layout(
        title="Semantic Map Explorer — Entropy Embedding Atlas",
        title_font_size=20,
        template="plotly_white",
        width=1200,
        height=800,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1),
        hovermode="closest",
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
    )

    return fig


def build_category_figure(
    coords_2d: np.ndarray,
    sentences: list[str],
    labels: list[str],
    entropies: np.ndarray,
) -> go.Figure:
    """Alternative view: color by category instead of entropy."""

    x = coords_2d[:, 0]
    y = coords_2d[:, 1]

    # Keep axis ranges fixed so legend toggling does not autoscale/re-jumble the view.
    x_pad = max(1e-6, 0.05 * float(np.max(x) - np.min(x)))
    y_pad = max(1e-6, 0.05 * float(np.max(y) - np.min(y)))
    x_range = [float(np.min(x) - x_pad), float(np.max(x) + x_pad)]
    y_range = [float(np.min(y) - y_pad), float(np.max(y) + y_pad)]

    category_colors = {
        "tech": "#1f77b4",
        "security": "#d62728",
        "casual": "#2ca02c",
        "ambiguous": "#ff7f0e",
        "dev": "#9467bd",
        "sqli_payload": "#e377c2",
        "xss_payload": "#bcbd22",
        "http_traffic": "#17becf",
        "philosophy": "#8c564b",
    }

    fig = go.Figure()

    for cat, color in category_colors.items():
        mask = [i for i, l in enumerate(labels) if l == cat]
        if not mask:
            continue
        hover = [
            f"<b>{labels[i]}</b><br>{sentences[i][:80]}<br>entropy: {entropies[i]:.3f}"
            for i in mask
        ]
        fig.add_trace(
            go.Scatter(
                x=[x[i] for i in mask],
                y=[y[i] for i in mask],
                mode="markers",
                name=cat,
                marker=dict(size=8, color=color, opacity=0.9, line=dict(width=0.5, color="white")),
                text=hover,
                hoverinfo="text",
                ids=[f"p-{i}" for i in mask],
                customdata=np.array(mask),
            )
        )

    fig.update_layout(
        title="Semantic Map — Colored by Category",
        title_font_size=20,
        template="plotly_white",
        width=1200,
        height=800,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=x_range),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1, range=y_range),
        hovermode="closest",
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(font=dict(size=12), traceorder="normal"),
        uirevision="category-map-stable-v1",
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
    )

    return fig
