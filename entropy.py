"""
Entropy computation — measures how "confused" each point's neighborhood is.
"""

import numpy as np


def neighborhood_entropy(
    distances: np.ndarray,
    temperature: float = 0.75,
    normalize: bool = True,
) -> np.ndarray:
    """
    Compute Shannon entropy of the similarity distribution for each point's
    k nearest neighbors.

    Args:
        distances: (n, k) cosine distances from KNN (0 = identical, 2 = opposite)

    Returns:
        entropies: (n,) entropy value per point
    """
    # Convert cosine distance -> similarity (1 - distance)
    similarities = 1.0 - distances

    # Clamp to avoid negatives / zeros
    similarities = np.clip(similarities, 1e-10, None)

    # Temperature sharpening (T < 1 sharpens, T > 1 smooths).
    temp = max(1e-3, float(temperature))
    weights = np.exp(np.log(similarities) / temp)

    # Normalize each row to get a probability distribution
    row_sums = weights.sum(axis=1, keepdims=True)
    probs = weights / row_sums

    # Shannon entropy: H = -Σ p(x) log p(x)
    entropies = -np.sum(probs * np.log(probs + 1e-10), axis=1)

    if normalize and distances.shape[1] > 1:
        # Normalized entropy in [0, 1] for stable comparison across different k.
        entropies = entropies / np.log(distances.shape[1])

    return entropies


def entropy_stats(entropies: np.ndarray) -> dict:
    """Quick summary stats for entropy values."""
    return {
        "min": float(np.min(entropies)),
        "max": float(np.max(entropies)),
        "mean": float(np.mean(entropies)),
        "std": float(np.std(entropies)),
    }
