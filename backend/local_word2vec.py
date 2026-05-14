"""Small Word2Vec-compatible fallback used when Gensim is unavailable locally."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np


class LocalKeyedVectors:
    """Dictionary-like token vector store with the subset of Gensim API we need."""

    def __init__(self, vectors: dict[str, np.ndarray]):
        self.vectors = vectors

    def __contains__(self, token: str) -> bool:
        return token in self.vectors

    def __getitem__(self, token: str) -> np.ndarray:
        return self.vectors[token]


class LocalWord2Vec:
    """Deterministic local embedding model shaped like Gensim's Word2Vec."""

    def __init__(
        self,
        sentences: list[list[str]] | None = None,
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 1,
        workers: int = 4,
        seed: int = 42,
    ):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.seed = seed
        self.wv = LocalKeyedVectors({})

        if sentences is not None:
            self._fit(sentences)

    def _fit(self, sentences: list[list[str]]) -> None:
        counts: dict[str, int] = {}
        for sentence in sentences:
            for token in sentence:
                counts[token] = counts.get(token, 0) + 1

        vectors = {
            token: self._vector_for_token(token)
            for token, count in counts.items()
            if count >= self.min_count
        }
        self.wv = LocalKeyedVectors(vectors)

    def _vector_for_token(self, token: str) -> np.ndarray:
        digest = hashlib.sha256(f"{self.seed}:{token}".encode("utf-8")).digest()
        token_seed = int.from_bytes(digest[:8], "little", signed=False)
        rng = np.random.default_rng(token_seed)
        return rng.normal(0, 0.35, self.vector_size).astype(np.float32)

    def save(self, path: str | Path) -> None:
        with Path(path).open("wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, path: str | Path) -> "LocalWord2Vec":
        with Path(path).open("rb") as file:
            return pickle.load(file)
