"""
Feature Engineering Module
"""

import numpy as np
import pandas as pd


def add_trade_features(df):
    """
    Create trade-level features.
    """

    df = df.copy()

    # -------------------------
    # Profit Indicators
    # -------------------------

    df["is_profit"] = (
        df["Closed_PnL"] > 0
    ).astype(int)

    df["is_loss"] = (
        df["Closed_PnL"] < 0
    ).astype(int)

    # -------------------------
    # Absolute PnL
    # -------------------------

    df["abs_pnl"] = (
        df["Closed_PnL"]
        .abs()
    )

    # -------------------------
    # Net PnL
    # -------------------------

    if "Fee" in df.columns:

        df["net_pnl"] = (
            df["Closed_PnL"] - df["Fee"]
        )

    else:

        df["net_pnl"] = (
            df["Closed_PnL"]
        )

    # -------------------------
    # Trade Efficiency
    # -------------------------

    df["pnl_per_dollar"] = (
    df["Closed_PnL"] /
    df["Size_USD"].replace(0, np.nan)
)

    df["pnl_per_dollar"] = (
        df["pnl_per_dollar"]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    # -------------------------
    # Fee Ratio
    # -------------------------

    if "Fee" in df.columns:

        df["fee_ratio"] = (
            df["Fee"]
            / df["Size_USD"]
        )

    else:

        df["fee_ratio"] = 0

    # -------------------------
    # Large Trade Flag
    # -------------------------

    trade_threshold = (
        df["Size_USD"]
        .quantile(0.75)
    )

    df["large_trade"] = (
        df["Size_USD"] > trade_threshold
    ).astype(int)

    # -------------------------
    # Very Large Trade Flag
    # -------------------------

    huge_trade_threshold = (
        df["Size_USD"]
        .quantile(0.95)
    )

    df["huge_trade"] = (
        df["Size_USD"] > huge_trade_threshold
    ).astype(int)

    # -------------------------
    # Sentiment Group
    # -------------------------

    fear_states = [
        "Extreme Fear",
        "Fear"
    ]

    greed_states = [
        "Greed",
        "Extreme Greed"
    ]

    def sentiment_group(x):

        if x in fear_states:
            return "Fear"

        if x in greed_states:
            return "Greed"

        return "Neutral"

    df["sentiment_group"] = (
        df["classification"]
        .apply(sentiment_group)
    )

    return df


def add_time_features(df):
    """
    Extract time-based features.
    """

    df = df.copy()

    df["year"] = (
        df["Timestamp_IST"]
        .dt.year
    )

    df["month"] = (
        df["Timestamp_IST"]
        .dt.month
    )

    df["day"] = (
        df["Timestamp_IST"]
        .dt.day
    )

    df["weekday"] = (
        df["Timestamp_IST"]
        .dt.day_name()
    )

    df["hour"] = (
        df["Timestamp_IST"]
        .dt.hour
    )

    return df


def add_risk_features(df):
    """
    Create risk indicators.
    """

    df = df.copy()

    # High Risk Trades

    size_q90 = (
        df["Size_USD"]
        .quantile(0.90)
    )

    df["high_risk_trade"] = (
        df["Size_USD"] > size_q90
    ).astype(int)

    # Extreme Loss Flag

    pnl_q10 = (
        df["Closed_PnL"]
        .quantile(0.10)
    )

    df["extreme_loss"] = (
        df["Closed_PnL"] < pnl_q10
    ).astype(int)

    return df


def build_features(df):
    """
    Master feature pipeline.
    """

    df = add_trade_features(df)

    df = add_time_features(df)

    df = add_risk_features(df)

    return df