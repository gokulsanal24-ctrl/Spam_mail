# Spam Email Detector

A deployable Flask web app that classifies messages as **Spam** or **Not Spam (Ham)** using NLTK preprocessing, Gensim Word2Vec embeddings, and a Gaussian Naive Bayes classifier.

## Features

- NLTK lowercase cleaning, punctuation removal, special character removal, tokenization, stopword removal, and Porter stemming
- Gensim Word2Vec trained with `vector_size=100`, `window=5`, `min_count=1`, `workers=4`
- Average word embeddings for sentence vectors
- Naive Bayes classifier with train/test split
- Accuracy, precision, recall, F1-score, and confusion matrix
- Flask REST API returning JSON
- Responsive glassmorphism UI with dark mode, loading animation, probability meter, metrics chart, confusion matrix, and prediction history
- CSV/XLSX/XLS batch upload with drag-and-drop predictions

## Project Structure

```text
spam-email-detector/
├── backend/
│   ├── app.py
│   ├── train_model.py
│   ├── preprocess.py
│   ├── utils.py
│   ├── model.pkl
│   ├── word2vec.model
│   ├── requirements.txt
│   └── evaluation.py
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── script.js
│   └── assets/
├── dataset/
│   └── spam.csv
├── .gitignore
├── README.md
├── runtime.txt
└── render.yaml
```

`model.pkl`, `word2vec.model`, and `metrics.json` are generated after training.

## VS Code Local Setup

Use **Python 3.11** for the smoothest local setup. The scientific NLP stack used by Gensim, NumPy, and SciPy may require source compilation on newer Python versions.

Open a terminal in the project root:

```bash
cd spam-email-detector
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r backend\requirements.txt
python backend\train_model.py
python backend\app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Dataset

The included `dataset/spam.csv` is a small starter dataset so the app runs immediately. For better accuracy, replace it with a larger spam dataset using columns like:

```csv
label,message
ham,Are we meeting today?
spam,You won a free prize!
```

Kaggle SMS Spam Collection style columns `v1` and `v2` are also supported.

## API Testing

Health check:

```bash
curl http://127.0.0.1:5000/api/health
```

Prediction:

```bash
curl -X POST http://127.0.0.1:5000/api/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"message\":\"Congratulations! You won a free prize. Claim now.\"}"
```

Example JSON response:

```json
{
  "prediction": "Spam",
  "label": "spam",
  "confidence": 99.4,
  "spam_probability": 99.4,
  "ham_probability": 0.6,
  "tokens": ["congratul", "free", "prize", "claim"]
}
```

Metrics:

```bash
curl http://127.0.0.1:5000/api/metrics
```

Batch CSV or Excel upload:

```bash
curl -X POST http://127.0.0.1:5000/api/predict-batch ^
  -F "file=@dataset/spam.csv"
```

## Render Deployment

1. Push the repository to GitHub.
2. Create a new **Blueprint** on Render.
3. Select the repository containing `render.yaml`.
4. Render will run:

```bash
pip install -r backend/requirements.txt && python backend/train_model.py
```

5. Render will start the API with:

```bash
gunicorn --chdir backend app:app
```

## GitHub Upload Steps

```bash
git init
git add .
git commit -m "Build spam email detector"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/spam-email-detector.git
git push -u origin main
```

## UI Screenshot Design

Expected first screen:

```text
┌──────────────────────────────────────────────────────────────┐
│ NLP + Word2Vec + Naive Bayes          [Dark mode toggle]     │
│ Spam Email Detector                                          │
├───────────────────────────────┬──────────────────────────────┤
│ Email Scanner                 │ Prediction                   │
│ [ large message textarea ]    │ Spam detected / Ham          │
│ [ animated Predict button ]   │ Probability meter            │
├───────────────────────────────┼──────────────────────────────┤
│ Model Metrics                 │ Prediction History           │
│ Accuracy / Precision bars     │ Recent predictions           │
│ Confusion matrix              │                              │
└───────────────────────────────┴──────────────────────────────┘
```

## Notes

- This project intentionally does not use TF-IDF or CountVectorizer.
- Gaussian Naive Bayes is used because averaged Word2Vec vectors contain negative continuous values.
- If model files are missing, run `python backend/train_model.py` before starting Flask.
