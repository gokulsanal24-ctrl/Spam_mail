"""Text preprocessing utilities for the spam detector."""

import re
import string
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize


def ensure_nltk_data() -> None:
    """Download the small NLTK resources required by the app if missing."""
    resources = {
        "corpora/stopwords": "stopwords",
    }

    for resource_path, package_name in resources.items():
        try:
            nltk.data.find(resource_path)
        except (LookupError, OSError):
            try:
                nltk.download(package_name, quiet=True)
            except Exception:
                pass


@lru_cache(maxsize=1)
def _stop_words() -> set[str]:
    """Return cached English stop words."""
    ensure_nltk_data()
    try:
        return set(stopwords.words("english"))
    except LookupError:
        return {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "for",
            "from",
            "has",
            "have",
            "in",
            "is",
            "it",
            "of",
            "on",
            "or",
            "that",
            "the",
            "this",
            "to",
            "was",
            "with",
            "you",
            "your",
        }


@lru_cache(maxsize=1)
def _stemmer() -> PorterStemmer:
    """Return a cached Porter stemmer instance."""
    return PorterStemmer()


def preprocess_text(text: str) -> list[str]:
    """Clean, tokenize, remove stopwords, and stem a message."""
    ensure_nltk_data()

    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = wordpunct_tokenize(text)
    stop_words = _stop_words()
    stemmer = _stemmer()

    return [
        stemmer.stem(token)
        for token in tokens
        if token not in stop_words and len(token) > 1
    ]
