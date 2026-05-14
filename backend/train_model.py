"""Train Word2Vec embeddings and a Naive Bayes spam classifier."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

from evaluation import evaluate_classifier
from preprocess import preprocess_text
from utils import MODEL_PATH, VECTOR_SIZE, WORD2VEC_PATH, save_metrics, save_pickle, sentence_vector

try:
    from gensim.models import Word2Vec
except ModuleNotFoundError:
    from local_word2vec import LocalWord2Vec as Word2Vec

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT_DIR / "dataset" / "spam.csv"


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str:
    """Find a column by common dataset naming conventions."""
    normalized = {column.lower().strip(): column for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    raise ValueError(f"Missing expected column. Tried: {', '.join(candidates)}")


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load a CSV with label and message/text columns."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    data = pd.read_csv(path, encoding="latin-1")
    label_col = _find_column(list(data.columns), ("label", "v1", "class", "target"))
    text_col = _find_column(list(data.columns), ("message", "text", "v2", "email", "content"))

    data = data[[label_col, text_col]].rename(columns={label_col: "label", text_col: "message"})
    data = data.dropna(subset=["label", "message"])
    data["label"] = data["label"].astype(str).str.lower().str.strip()
    data["target"] = data["label"].map({"ham": 0, "not spam": 0, "not_spam": 0, "spam": 1})
    data = data.dropna(subset=["target"])
    data["target"] = data["target"].astype(int)

    if data.empty:
        raise ValueError("Dataset has no valid spam/ham rows.")

    return data


def train() -> dict:
    """Train and save the Word2Vec model, classifier, and metrics."""
    data = load_dataset()
    data["tokens"] = data["message"].apply(preprocess_text)

    word2vec_model = Word2Vec(
        sentences=data["tokens"].tolist(),
        vector_size=VECTOR_SIZE,
        window=5,
        min_count=1,
        workers=4,
        seed=42,
    )
    word2vec_model.save(str(WORD2VEC_PATH))

    features = [sentence_vector(tokens, word2vec_model) for tokens in data["tokens"]]
    labels = data["target"].tolist()

    stratify = labels if min(labels.count(0), labels.count(1)) >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    classifier = GaussianNB()
    classifier.fit(x_train, y_train)
    save_pickle(classifier, MODEL_PATH)

    predictions = classifier.predict(x_test)
    metrics = evaluate_classifier(y_test, predictions)
    save_metrics(metrics)
    return metrics


if __name__ == "__main__":
    result = train()
    print("Training complete")
    print(result)
