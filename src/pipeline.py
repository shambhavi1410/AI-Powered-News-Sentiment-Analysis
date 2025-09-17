import pandas as pd
from src.data.collector import fetch_news, save_raw_csv
from src.preprocessing.text import preprocess_series
from src.sentiment.rule_based import apply_rule_based
from src.sentiment.ml_model import predict_sentiment
from src.utils.config import PROCESSED_DATA_PATH


def run_pipeline(query: str = "technology", max_articles: int = 500, method: str = "rule") -> str:
    df = fetch_news(query=query, max_articles=max_articles)
    save_raw_csv(df)

    df["clean_text"] = preprocess_series(df.get("title"))

    if method == "rule":
        df_final = apply_rule_based(df, text_col="clean_text")
    else:
        labels = predict_sentiment(df["clean_text"].fillna("").astype(str).tolist())
        df_final = df.copy()
        df_final["sentiment"] = labels

    df_final.to_csv(PROCESSED_DATA_PATH, index=False)
    return PROCESSED_DATA_PATH


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Complete pipeline: collect, preprocess, analyze, save")
    parser.add_argument("--query", default="technology")
    parser.add_argument("--max_articles", type=int, default=500)
    parser.add_argument("--method", choices=["rule", "ml"], default="rule")
    args = parser.parse_args()

    out = run_pipeline(args.query, args.max_articles, args.method)
    print(f"Processed data saved to {out}")
