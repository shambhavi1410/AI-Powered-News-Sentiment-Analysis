from typing import Literal, Tuple
import pandas as pd
import nltk
from textblob import TextBlob
import numpy as np

# Ensure vader lexicon
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)

from nltk.sentiment import SentimentIntensityAnalyzer

_sia = SentimentIntensityAnalyzer()

Label = Literal["Positive", "Neutral", "Negative"]
Intensity = Literal["Very Strong", "Strong", "Moderate", "Weak", "Very Weak"]

def classify_polarity(score: float, pos_th: float = 0.05, neg_th: float = -0.05) -> Label:
    if score >= pos_th:
        return "Positive"
    if score <= neg_th:
        return "Negative"
    return "Neutral"

def classify_intensity(score: float) -> Intensity:
    """Classify sentiment intensity based on score magnitude"""
    abs_score = abs(score)
    if abs_score >= 0.8:
        return "Very Strong"
    elif abs_score >= 0.6:
        return "Strong"
    elif abs_score >= 0.4:
        return "Moderate"
    elif abs_score >= 0.2:
        return "Weak"
    else:
        return "Very Weak"

def get_sentiment_with_intensity(score: float) -> Tuple[Label, Intensity]:
    """Get both sentiment label and intensity"""
    label = classify_polarity(score)
    intensity = classify_intensity(score)
    return label, intensity


def vader_sentiment(text: str) -> float:
    if not isinstance(text, str) or not text:
        return 0.0
    scores = _sia.polarity_scores(text)
    return scores.get("compound", 0.0)


def textblob_sentiment(text: str) -> float:
    if not isinstance(text, str) or not text:
        return 0.0
    return float(TextBlob(text).sentiment.polarity)


def rule_based_score(text: str, method: str = "hybrid") -> float:
    if method == "vader":
        return vader_sentiment(text)
    if method == "textblob":
        return textblob_sentiment(text)
    # hybrid average
    return 0.5 * vader_sentiment(text) + 0.5 * textblob_sentiment(text)


def apply_rule_based(df: pd.DataFrame, text_col: str = "title", method: str = "hybrid") -> pd.DataFrame:
    tmp = df.copy()
    tmp["rb_score"] = tmp[text_col].fillna("").astype(str).map(lambda s: rule_based_score(s, method))
    tmp["sentiment"] = tmp["rb_score"].map(classify_polarity)
    tmp["intensity"] = tmp["rb_score"].map(classify_intensity)
    return tmp
