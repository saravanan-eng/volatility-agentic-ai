import pandas as pd
from transformers import pipeline

sentiment_model = pipeline(
    "sentiment-analysis",
    model="ProsusAI/finbert"
)

def compute_sentiment(text):
    result = sentiment_model(text)[0]
    score = result["score"]
    return score if result["label"] == "positive" else -score


def process_news():
    print("📰 Processing news sentiment...")

    news = pd.read_csv("data/raw/news.csv")
    news["sentiment"] = news["headline"].apply(compute_sentiment)

    daily_sentiment = (
        news.groupby("date")["sentiment"]
        .mean()
        .reset_index()
    )

    output_path = "data/processed/sentiment_data.csv"
    daily_sentiment.to_csv(output_path, index=False)

    print(f"✅ Sentiment data saved to {output_path}")
    return daily_sentiment


if __name__ == "__main__":
    process_news()
