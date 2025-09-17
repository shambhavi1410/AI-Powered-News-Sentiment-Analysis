import os
from typing import List
import joblib
import nltk
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from src.utils.config import MODEL_PATH

# Ensure dataset
try:
    nltk.data.find("corpora/movie_reviews")
except LookupError:
    nltk.download("movie_reviews", quiet=True)

from nltk.corpus import movie_reviews


def load_movie_reviews() -> pd.DataFrame:
    docs: List[str] = []
    labels: List[str] = []
    for category in movie_reviews.categories():
        for fileid in movie_reviews.fileids(category):
            docs.append(movie_reviews.raw(fileid))
            labels.append("Positive" if category == "pos" else "Negative")
    return pd.DataFrame({"text": docs, "label": labels})


def train_and_save_model(output_path: str = MODEL_PATH) -> dict:
    df = load_movie_reviews()
    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=200, n_jobs=None)),
        ]
    )
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(pipeline, output_path)

    return {"accuracy": acc, "report": report, "model_path": output_path}


def load_model(path: str = MODEL_PATH):
    if not os.path.exists(path):
        train_and_save_model(path)
    return joblib.load(path)


def predict_sentiment(texts: List[str], path: str = MODEL_PATH) -> List[str]:
    model = load_model(path)
    return list(model.predict(texts))
