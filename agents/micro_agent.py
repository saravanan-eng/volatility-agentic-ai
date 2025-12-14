import yfinance as yf
import pandas as pd
from utils.config import DATA_START, DATA_END, ASSET_SYMBOL

def fetch_market_data():
    print("Fetching market data...")
    
    data = yf.download(
        ASSET_SYMBOL,
        start=DATA_START,
        end=DATA_END
    )

    data = data[['Open', 'High', 'Low', 'Close', 'Volume']]
    data.dropna(inplace=True)

    output_path = "data/raw/market_data.csv"
    data.to_csv(output_path)

    print(f"Market data saved to {output_path}")
    return data


if __name__ == "__main__":
    fetch_market_data()
