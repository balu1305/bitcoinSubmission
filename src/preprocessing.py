"""
Data Cleaning & Preprocessing
"""

import pandas as pd

from src.config import SENTIMENT_MAP


def preprocess_trader_data(df):

    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.replace(" ", "_")
    )

    numeric_cols = [
        "Execution_Price",
        "Size_Tokens",
        "Size_USD",
        "Closed_PnL",
        "Fee"
    ]

    for col in numeric_cols:

        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    df["Timestamp_IST"] = pd.to_datetime(
        df["Timestamp_IST"],
        errors="coerce"
    )

    df["date"] = df["Timestamp_IST"].dt.date

    df.dropna(
        subset=["Closed_PnL"],
        inplace=True
    )

    return df


def preprocess_sentiment_data(df):

    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
    )

    df["date"] = pd.to_datetime(
        df["date"]
    ).dt.date

    df["sentiment_score"] = (
        df["classification"]
        .map(SENTIMENT_MAP)
    )

    return df


def merge_datasets(
        trader_df,
        sentiment_df
):

    merged_df = trader_df.merge(
        sentiment_df[
            [
                "date",
                "classification",
                "sentiment_score"
            ]
        ],
        on="date",
        how="inner"
    )

    print(
        f"Merged Dataset Shape: {merged_df.shape}"
    )

    return merged_df