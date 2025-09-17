import os
import time
import math
import requests
import pandas as pd
from typing import List, Dict, Optional
from datetime import datetime

from src.utils.config import NEWSAPI_KEY, RAW_DATA_PATH

NEWSAPI_URL = "https://newsapi.org/v2/everything"


def fetch_news(
    query: str = "news",
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    language: str = "en",
    page_size: int = 100,
    max_articles: int = 500,
    sort_by: str = "publishedAt",
) -> pd.DataFrame:
    if not NEWSAPI_KEY:
        raise ValueError("Missing NEWSAPI_KEY. Set it in .env")

    params = {
        "q": query,
        "language": language,
        "pageSize": page_size,
        "sortBy": sort_by,
        "apiKey": NEWSAPI_KEY,
    }
    if from_date:
        params["from"] = from_date
    if to_date:
        params["to"] = to_date

    pages = math.ceil(max_articles / page_size)
    all_articles: List[Dict] = []

    for page in range(1, pages + 1):
        params["page"] = page
        resp = requests.get(NEWSAPI_URL, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        articles = payload.get("articles", [])
        if not articles:
            break
        for a in articles:
            all_articles.append(
                {
                    "source": a.get("source", {}).get("name"),
                    "author": a.get("author"),
                    "title": a.get("title"),
                    "description": a.get("description"),
                    "content": a.get("content"),
                    "url": a.get("url"),
                    "publishedAt": a.get("publishedAt"),
                }
            )
        if len(all_articles) >= max_articles:
            break
        time.sleep(1)

    df = pd.DataFrame(all_articles)
    # Drop duplicates by url/title
    if not df.empty:
        df.drop_duplicates(subset=[c for c in ["url", "title"] if c in df.columns], inplace=True)
    return df


def save_raw_csv(df: pd.DataFrame, path: str = RAW_DATA_PATH) -> str:
    if df.empty:
        raise ValueError("No data to save")
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch news via NewsAPI and save CSV")
    parser.add_argument("--query", default="technology")
    parser.add_argument("--from_date", default=None)
    parser.add_argument("--to_date", default=None)
    parser.add_argument("--max_articles", type=int, default=500)
    args = parser.parse_args()

    df = fetch_news(
        query=args.query,
        from_date=args.from_date,
        to_date=args.to_date,
        max_articles=args.max_articles,
    )
    path = save_raw_csv(df)
    print(f"Saved {len(df)} articles to {path}")
