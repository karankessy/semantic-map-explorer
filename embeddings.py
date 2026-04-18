"""
Embedding layer — converts sentences to dense vectors using sentence-transformers.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# Using a lightweight but solid model (~80MB)
MODEL_NAME = "all-MiniLM-L6-v2"


def get_embeddings(sentences: list[str], model_name: str = MODEL_NAME) -> np.ndarray:
    """Encode sentences into 384-dim embeddings."""
    model = SentenceTransformer(model_name)
    embeddings = model.encode(sentences, show_progress_bar=True, convert_to_numpy=True)
    return embeddings
