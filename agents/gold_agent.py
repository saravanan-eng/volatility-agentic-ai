import yfinance as yf
from utils.config import DATA_START, DATA_END, GOLD_SYMBOL

def fetch_gold_data():
    print("🥇 Fetching gold price data...")

    gold = yf.download(
        GOLD_SYMBOL,
        start=DATA_START,
        end=DATA_END,
        progress=False
    )

    gold = gold[["Open", "High", "Low", "Close", "Volume"]]
    gold.dropna(inplace=True)

    output_path = "data/raw/gold_data.csv"
    gold.to_csv(output_path)

    print(f"✅ Gold data saved to {output_path}")
    return gold


if __name__ == "__main__":
    fetch_gold_data()
