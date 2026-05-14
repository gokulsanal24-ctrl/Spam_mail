"""Flask REST API for the spam email detector."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

try:
    from flask_cors import CORS
except ModuleNotFoundError:
    def CORS(app):
        return app

from preprocess import preprocess_text
from utils import BASE_DIR, MODEL_PATH, WORD2VEC_PATH, load_metrics, load_pickle, load_word2vec, sentence_vector

FRONTEND_DIR = BASE_DIR.parent / "frontend"
DATASET_PATH = BASE_DIR.parent / "dataset" / "spam.csv"
ALLOWED_UPLOADS = {".csv", ".xlsx", ".xls"}

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app)

classifier = None
word2vec_model = None


def load_models() -> None:
    """Load trained models once when the app starts."""
    global classifier, word2vec_model
    classifier = load_pickle()
    word2vec_model = load_word2vec()


def ensure_models_ready() -> None:
    """Train from the bundled dataset if saved model files do not exist yet."""
    if MODEL_PATH.exists() and WORD2VEC_PATH.exists():
        load_models()
        return

    if not DATASET_PATH.exists():
        return

    try:
        from train_model import train

        train()
        load_models()
    except Exception as exc:
        app.logger.warning("Automatic training failed: %s", exc)


def predict_text(message: str) -> dict:
    """Run preprocessing, vectorization, and prediction for one message."""
    tokens = preprocess_text(message)
    vector = sentence_vector(tokens, word2vec_model).reshape(1, -1)
    predicted_class = int(classifier.predict(vector)[0])

    probabilities = classifier.predict_proba(vector)[0]
    spam_probability = float(probabilities[1])
    ham_probability = float(probabilities[0])
    confidence = spam_probability if predicted_class == 1 else ham_probability

    return {
        "prediction": "Spam" if predicted_class == 1 else "Ham",
        "label": "spam" if predicted_class == 1 else "ham",
        "confidence": round(confidence * 100, 2),
        "spam_probability": round(spam_probability * 100, 2),
        "ham_probability": round(ham_probability * 100, 2),
        "tokens": tokens,
    }


def find_message_column(columns: list[str]) -> str | None:
    """Pick a likely text column from uploaded CSV or Excel files."""
    candidates = ("message", "text", "email", "content", "body", "mail", "v2")
    normalized = {column.lower().strip(): column for column in columns}

    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]

    return columns[0] if columns else None


def read_uploaded_table(file_storage) -> pd.DataFrame:
    """Read an uploaded CSV or Excel file into a DataFrame."""
    suffix = Path(file_storage.filename or "").suffix.lower()
    if suffix not in ALLOWED_UPLOADS:
        raise ValueError("Upload a CSV, XLSX, or XLS file.")

    if suffix == ".csv":
        return pd.read_csv(file_storage, encoding="latin-1")

    return pd.read_excel(file_storage)


@app.route("/")
def index():
    """Serve the frontend."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:path>")
def frontend_assets(path: str):
    """Serve static frontend files."""
    return send_from_directory(FRONTEND_DIR, path)


@app.route("/api/health", methods=["GET"])
def health():
    """Report API and model status."""
    return jsonify(
        {
            "status": "ok",
            "models_loaded": classifier is not None and word2vec_model is not None,
        }
    )


@app.route("/api/metrics", methods=["GET"])
def metrics():
    """Return saved evaluation metrics."""
    return jsonify(load_metrics())


@app.route("/api/predict", methods=["POST"])
def predict():
    """Classify submitted text as spam or ham."""
    if classifier is None or word2vec_model is None:
        ensure_models_ready()

    if classifier is None or word2vec_model is None:
        return jsonify({"error": "Model files are missing. Run python backend/train_model.py first."}), 503

    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()

    if not message:
        return jsonify({"error": "Message text is required."}), 400

    return jsonify(predict_text(message))


@app.route("/api/predict-batch", methods=["POST"])
def predict_batch():
    """Classify each row in an uploaded CSV or Excel file."""
    if classifier is None or word2vec_model is None:
        ensure_models_ready()

    if classifier is None or word2vec_model is None:
        return jsonify({"error": "Model files are missing. Run python backend/train_model.py first."}), 503

    if "file" not in request.files:
        return jsonify({"error": "Upload field named 'file' is required."}), 400

    try:
        data = read_uploaded_table(request.files["file"])
        message_column = request.form.get("message_column") or find_message_column(list(data.columns))

        if not message_column or message_column not in data.columns:
            return jsonify({"error": "Could not find a message/text column in the uploaded file."}), 400

        rows = []
        for index, raw_message in data[message_column].dropna().astype(str).head(200).items():
            result = predict_text(raw_message)
            rows.append({"row": int(index) + 1, "message": raw_message, **result})

        spam_count = sum(1 for row in rows if row["label"] == "spam")
        ham_count = len(rows) - spam_count

        return jsonify(
            {
                "message_column": message_column,
                "total": len(rows),
                "spam_count": spam_count,
                "ham_count": ham_count,
                "rows": rows,
            }
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Batch prediction failed")
        return jsonify({"error": f"Could not process file: {exc}"}), 500


ensure_models_ready()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
