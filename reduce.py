"""
Dimensionality reduction — project 384D → 2D for visualization.
"""

import numpy as np


def reduce_umap(embeddings: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1) -> np.ndarray:
    """Reduce to 2D using UMAP (faster, cleaner topology)."""
    import umap

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="cosine",
        random_state=42,
    )
    return np.asarray(reducer.fit_transform(embeddings), dtype=np.float64)


def reduce_tsne(embeddings: np.ndarray, perplexity: float = 30.0) -> np.ndarray:
    """Reduce to 2D using t-SNE (better cluster separation)."""
    from sklearn.manifold import TSNE

    reducer = TSNE(
        n_components=2,
        perplexity=perplexity,
        metric="cosine",
        random_state=42,
        init="pca",
        learning_rate="auto",
    )
    return np.asarray(reducer.fit_transform(embeddings), dtype=np.float64)
