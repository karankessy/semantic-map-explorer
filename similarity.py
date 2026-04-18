"""
Similarity & KNN graph — builds the local atlas structure.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors


def cosine_sim_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Full pairwise cosine similarity matrix."""
    return cosine_similarity(embeddings)


def build_knn_graph(
    embeddings: np.ndarray,
    k: int = 10,
    shortlist_factor: int = 4,
    min_similarity: float = 0.25,
    mutual: bool = True,
    rerank_alpha: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a curated KNN graph.

    Returns:
        distances: (n, k) array of distances to k nearest neighbors
        indices:   (n, k) array of neighbor indices
    """
    n = embeddings.shape[0]
    k_eff = max(1, min(k, n - 1))
    shortlist_k = max(k_eff + 1, min(n - 1, k_eff * max(2, shortlist_factor)))

    nn = NearestNeighbors(n_neighbors=shortlist_k + 1, metric="cosine", algorithm="brute")
    nn.fit(embeddings)
    raw_dist, raw_idx = nn.kneighbors(embeddings)

    # Drop self (first neighbor is always self with distance 0)
    raw_dist = raw_dist[:, 1:]
    raw_idx = raw_idx[:, 1:]
    raw_sim = 1.0 - raw_dist
    candidate_sets = [set(row.tolist()) for row in raw_idx]

    curated_indices = np.zeros((n, k_eff), dtype=int)
    curated_distances = np.ones((n, k_eff), dtype=float)

    for i in range(n):
        sim_map = {int(j): float(s) for j, s in zip(raw_idx[i], raw_sim[i])}
        scored: list[tuple[float, int, float]] = []

        for j, sim in sim_map.items():
            if sim < min_similarity:
                continue
            if mutual and i not in candidate_sets[j]:
                continue

            shared = len(candidate_sets[i] & candidate_sets[j])
            score = sim + rerank_alpha * (shared / max(1, shortlist_k))
            scored.append((score, j, sim))

        # Fallback: if strict curation drops too many neighbors, fill by best raw sim.
        if len(scored) < k_eff:
            for j, sim in sorted(sim_map.items(), key=lambda x: x[1], reverse=True):
                if j not in [s[1] for s in scored]:
                    scored.append((sim, j, sim))
                if len(scored) >= k_eff:
                    break

        scored.sort(key=lambda x: x[0], reverse=True)
        picked = scored[:k_eff]
        curated_indices[i, :] = [j for _, j, _ in picked]
        curated_distances[i, :] = [1.0 - sim for _, _, sim in picked]

    return curated_distances, curated_indices


def get_knn_edges(indices: np.ndarray, max_edges_per_node: int = 3) -> list[tuple[int, int]]:
    """Convert KNN index array to list of (source, target) edges."""
    edges: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for i, neighbors in enumerate(indices):
        for j in neighbors[:max_edges_per_node]:
            edge = (min(i, int(j)), max(i, int(j)))
            if edge in seen:
                continue
            seen.add(edge)
            edges.append(edge)
    return edges
