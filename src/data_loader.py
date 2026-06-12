"""
Data Loading Module
"""

import pandas as pd

from src.config import (
    TRADER_DATA_PATH,
    SENTIMENT_DATA_PATH
)


def load_trader_data():
    """
    Load Hyperliquid historical trader dataset.
    """

    df = pd.read_csv(TRADER_DATA_PATH)

    print(f"Trader Data Loaded: {df.shape}")

    return df


def load_sentiment_data():
    """
    Load Fear & Greed dataset.
    """

    df = pd.read_csv(SENTIMENT_DATA_PATH)

    print(f"Sentiment Data Loaded: {df.shape}")

    return df


def load_all_data():
    """
    Load both datasets.
    """

    trader_df = load_trader_data()
    sentiment_df = load_sentiment_data()

    return trader_df, sentiment_df