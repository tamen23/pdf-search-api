"""Embedding generation.

Thin wrapper around a sentence-transformers model. Embeddings are L2-normalized
so that an inner-product FAISS index yields cosine similarity directly, giving
scores in the intuitive ``[-1, 1]`` range used by the search response.

The model is loaded lazily on first use: importing this module (e.g. for a unit
test of another component) does not pay the model-loading cost.
"""

from __future__ import annotations

import numpy as np

from .config import MODEL_NAME


class Embedder:
    """Encodes text into normalized dense vectors on CPU."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self._model_name = model_name
        self._model = None  # lazily instantiated

    @property
    def model(self):
        """Return the underlying SentenceTransformer, loading it on first access."""
        if self._model is None:
            # Imported here so the heavy dependency is only required when an
            # embedding is actually computed.
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device="cpu")
        return self._model

    @property
    def dimension(self) -> int:
        """Embedding vector dimensionality for the loaded model."""
        return int(self.model.get_sentence_embedding_dimension())

    def warm_up(self) -> None:
        """Eagerly load the model so the first real call is not slow."""
        _ = self.model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into a ``(len(texts), dim)`` float32 array.

        Vectors are L2-normalized; an empty input returns an empty, correctly
        shaped array so callers can rely on the second dimension.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)
