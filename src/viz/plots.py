from typing import Optional, List
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np


def sentiment_distribution(df: pd.DataFrame, sentiment_col: str = "sentiment"):
    counts = df[sentiment_col].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette=["#2ca02c", "#1f77b4", "#d62728"])
    ax.set_title("Sentiment Distribution")
    ax.set_ylabel("Count")
    return fig


def sentiment_over_time(df: pd.DataFrame, date_col: str = "publishedAt", sentiment_col: str = "sentiment", freq: str = "D"):
    tmp = df.copy()
    if date_col in tmp.columns:
        tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
        tmp = tmp.dropna(subset=[date_col])
        grouped = tmp.groupby([pd.Grouper(key=date_col, freq=freq), sentiment_col]).size().reset_index(name="count")
        pivoted = grouped.pivot_table(index=date_col, columns=sentiment_col, values="count", fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 4))
        pivoted.plot(ax=ax)
        ax.set_title("Sentiment Over Time")
        ax.set_ylabel("Count")
        return fig
    fig, ax = plt.subplots()
    ax.text(0.5, 0.5, "No date column", ha="center")
    ax.axis("off")
    return fig


def wordcloud_from_text(df: pd.DataFrame, text_col: str = "title", sentiment_filter: Optional[str] = None):
    tmp = df.copy()
    if sentiment_filter and "sentiment" in tmp.columns:
        tmp = tmp[tmp["sentiment"] == sentiment_filter]
    text = " ".join(tmp[text_col].dropna().astype(str).tolist())
    if not text:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No text", ha="center")
        ax.axis("off")
        return fig
    wc = WordCloud(width=800, height=400, background_color="white").generate(text)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Word Cloud")
    return fig
