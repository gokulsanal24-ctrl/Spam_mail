"""Shared model, vector, and prediction helpers."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

try:
    from gensim.models import Word2Vec
except ModuleNotFoundError:
    from local_word2vec import LocalWord2Vec as Word2Vec

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
WORD2VEC_PATH = BASE_DIR / "word2vec.model"
METRICS_PATH = BASE_DIR / "metrics.json"
VECTOR_SIZE = 100


def sentence_vector(tokens: list[str], word2vec_model: Word2Vec) -> np.ndarray:
    """Average known Word2Vec token vectors into one sentence embedding."""
    vectors = [
        word2vec_model.wv[token]
        for token in tokens
        if token in word2vec_model.wv
    ]

    if not vectors:
        return np.zeros(word2vec_model.vector_size, dtype=np.float32)

    return np.mean(vectors, axis=0)


def load_pickle(path: Path = MODEL_PATH) -> Any:
    """Load a pickle model from disk."""
    with path.open("rb") as file:
        return pickle.load(file)


def save_pickle(model: Any, path: Path = MODEL_PATH) -> None:
    """Save a Python object as pickle."""
    with path.open("wb") as file:
        pickle.dump(model, file)


def load_word2vec(path: Path = WORD2VEC_PATH) -> Word2Vec:
    """Load the saved Gensim Word2Vec model."""
    try:
        return Word2Vec.load(str(path))
    except Exception:
        from local_word2vec import LocalWord2Vec

        return LocalWord2Vec.load(path)


def save_metrics(metrics: dict[str, Any], path: Path = METRICS_PATH) -> None:
    """Persist evaluation metrics for the API and UI."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def load_metrics(path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load model metrics if they have been generated."""
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)
