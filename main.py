#!/usr/bin/env python3
"""
Semantic Map Explorer — Mini Entropy Embedding Atlas
=====================================================

Pipeline:
  text → embedding → similarity → KNN graph → entropy → 2D projection → visualization

Run:
  python main.py                  # default UMAP
  python main.py --method tsne    # use t-SNE instead
  python main.py --query "your sentence here"   # see where a new sentence lands
"""

import argparse
import time

import numpy as np
import plotly.graph_objects as go

from data import SENTENCES, LABELS
from embeddings import get_embeddings
from similarity import build_knn_graph, get_knn_edges, cosine_sim_matrix
from entropy import neighborhood_entropy, entropy_stats
from reduce import reduce_umap, reduce_tsne
from visualize import build_figure, build_category_figure


def run_pipeline(
    method: str = "umap",
    k: int = 10,
    query: str | None = None,
    min_similarity: float = 0.25,
    shortlist_factor: int = 4,
    mutual_knn: bool = True,
    edge_neighbors: int = 3,
    entropy_temp: float = 0.75,
):
    sentences = list(SENTENCES)
    labels = list(LABELS)

    # ── Optional query injection ──────────────────────────────────
    if query:
        print(f"\n🔍 Query mode: \"{query}\"")
        sentences.append(query)
        labels.append("__query__")

    n = len(sentences)
    print(f"\n📦 Dataset: {n} sentences across {len(set(labels))} categories")

    # ── Step 1: Embeddings ────────────────────────────────────────
    print("\n⚡ Generating embeddings...")
    t0 = time.time()
    embeddings = get_embeddings(sentences)
    print(f"   Shape: {embeddings.shape}  ({time.time() - t0:.1f}s)")

    # ── Step 2: KNN graph ─────────────────────────────────────────
    print(
        f"\n🔗 Building curated KNN graph (k={k}, min_sim={min_similarity:.2f}, "
        f"mutual={mutual_knn})..."
    )
    distances, indices = build_knn_graph(
        embeddings,
        k=k,
        shortlist_factor=shortlist_factor,
        min_similarity=min_similarity,
        mutual=mutual_knn,
    )
    edges = get_knn_edges(indices, max_edges_per_node=edge_neighbors)
    sims = 1.0 - distances
    print(f"   Edges: {len(edges)}  avg_sim={np.mean(sims):.3f}  min_sim={np.min(sims):.3f}")

    # ── Step 3: Entropy ───────────────────────────────────────────
    print("\n🎲 Computing neighborhood entropy...")
    entropies = neighborhood_entropy(distances, temperature=entropy_temp, normalize=True)
    stats = entropy_stats(entropies)
    print(f"   min={stats['min']:.3f}  max={stats['max']:.3f}  "
          f"mean={stats['mean']:.3f}  std={stats['std']:.3f}")

    # Show highest / lowest entropy sentences
    top_idx = np.argsort(entropies)
    print("\n   🔵 Lowest entropy (cleanest meaning):")
    for i in top_idx[:5]:
        print(f"      [{labels[i]:>15}] H={entropies[i]:.3f}  \"{sentences[i][:60]}\"")
    print("\n   🔴 Highest entropy (most confused):")
    for i in top_idx[-5:]:
        print(f"      [{labels[i]:>15}] H={entropies[i]:.3f}  \"{sentences[i][:60]}\"")

    # ── Step 4: Dimensionality reduction ──────────────────────────
    print(f"\n📐 Reducing to 2D via {method.upper()}...")
    t0 = time.time()
    if method == "umap":
        coords = reduce_umap(embeddings)
    else:
        coords = reduce_tsne(embeddings)
    print(f"   Done ({time.time() - t0:.1f}s)")

    # ── Step 5: Visualization ─────────────────────────────────────
    print("\n🎨 Building interactive visualizations...")

    # Entropy map
    fig_entropy = build_figure(coords, sentences, labels, entropies, indices, edges)

    # If query mode, highlight the query point
    if query:
        qi = n - 1  # last point
        fig_entropy.add_trace(
            go.Scatter(
                x=[coords[qi, 0]],
                y=[coords[qi, 1]],
                mode="markers+text",
                marker=dict(size=16, color="lime", symbol="star", line=dict(width=2, color="white")),
                text=[f"QUERY: {query[:40]}"],
                textposition="top center",
                textfont=dict(color="lime", size=12),
                showlegend=False,
            )
        )
        # Show query neighbors
        print(f"\n   🔍 Query neighbors (k={k}):")
        for j in indices[qi]:
            sim = 1.0 - distances[qi][list(indices[qi]).index(j)]
            print(f"      [{labels[j]:>15}] sim={sim:.3f}  \"{sentences[j][:60]}\"")

    # Category map
    fig_category = build_category_figure(coords, sentences, labels, entropies)

    # Save to HTML
    fig_entropy.write_html("entropy_map.html", auto_open=True)
    fig_category.write_html("category_map.html", auto_open=False)

    print("\n✅ Done! Opened entropy_map.html in browser")
    print("   Also saved: category_map.html")

    # ── Payload analysis summary ──────────────────────────────────
    print("\n" + "=" * 60)
    print("🛡️  CYBERSECURITY PAYLOAD ANALYSIS")
    print("=" * 60)

    for cat in ["sqli_payload", "xss_payload", "http_traffic", "security"]:
        cat_mask = [i for i, l in enumerate(labels) if l == cat]
        if not cat_mask:
            continue
        cat_entropies = entropies[cat_mask]
        print(f"\n   {cat:>15}:  n={len(cat_mask):>3}  "
              f"H_mean={np.mean(cat_entropies):.3f}  "
              f"H_std={np.std(cat_entropies):.3f}")

    # Anomaly candidates (high entropy across all)
    threshold = np.percentile(entropies, 90)
    anomalies = [(i, entropies[i], sentences[i], labels[i])
                 for i in range(len(sentences)) if entropies[i] > threshold]
    print(f"\n   ⚠️  High-entropy anomaly candidates (top 10%, H > {threshold:.3f}):")
    for idx, h, sent, lab in sorted(anomalies, key=lambda x: -x[1])[:10]:
        print(f"      [{lab:>15}] H={h:.3f}  \"{sent[:60]}\"")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semantic Map Explorer")
    parser.add_argument("--method", choices=["umap", "tsne"], default="umap",
                        help="Dimensionality reduction method")
    parser.add_argument("--k", type=int, default=10, help="Number of nearest neighbors")
    parser.add_argument("--query", type=str, default=None,
                        help="Optional query sentence to locate on the map")
    parser.add_argument("--min-sim", type=float, default=0.25,
                        help="Minimum cosine similarity for curated neighbors")
    parser.add_argument("--shortlist-factor", type=int, default=4,
                        help="Raw neighbor shortlist multiplier before curation")
    parser.add_argument("--mutual-knn", action=argparse.BooleanOptionalAction, default=True,
                        help="Require mutual neighbors during curation")
    parser.add_argument("--edge-neighbors", type=int, default=3,
                        help="How many curated neighbors to draw as edges per node")
    parser.add_argument("--entropy-temp", type=float, default=0.75,
                        help="Entropy temperature (T<1 sharpens and lowers entropy)")
    args = parser.parse_args()

    run_pipeline(
        method=args.method,
        k=args.k,
        query=args.query,
        min_similarity=args.min_sim,
        shortlist_factor=args.shortlist_factor,
        mutual_knn=args.mutual_knn,
        edge_neighbors=args.edge_neighbors,
        entropy_temp=args.entropy_temp,
    )
