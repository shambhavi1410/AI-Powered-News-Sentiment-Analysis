import re
from typing import List
import pandas as pd
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

# Ensure resources
_RESOURCES = [
    ("stopwords", "corpora/stopwords"),
    ("wordnet", "corpora/wordnet"),
    ("omw-1.4", "corpora/omw-1.4"),
    ("punkt", "tokenizers/punkt"),
]
for pkg, path in _RESOURCES:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg, quiet=True)

_lemmatizer = WordNetLemmatizer()
_stopwords = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^A-Za-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    return [_lemmatizer.lemmatize(t) for t in tokens if t]


def preprocess_series(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .map(clean_text)
        .map(lambda s: [t for t in s.split() if t not in _stopwords])
        .map(lemmatize_tokens)
        .map(lambda toks: " ".join(toks))
    )
