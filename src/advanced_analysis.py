"""
Advanced Analysis Module
"""

import pandas as pd
import numpy as np


# =====================================================
# COIN PERFORMANCE ANALYSIS
# =====================================================

def coin_performance_analysis(df):

    summary = (
        df.groupby("Coin")
        .agg(
            total_pnl=("Closed_PnL", "sum"),
            avg_pnl=("Closed_PnL", "mean"),
            trade_count=("Closed_PnL", "count"),
            win_rate=("is_profit", "mean"),
            volume=("Size_USD", "sum")
        )
        .sort_values(
            "total_pnl",
            ascending=False
        )
        .round(4)
    )

    return summary


# =====================================================
# DAY OF WEEK ANALYSIS
# =====================================================

def weekday_analysis(df):

    summary = (
        df.groupby("weekday")
        .agg(
            avg_pnl=("Closed_PnL", "mean"),
            total_pnl=("Closed_PnL", "sum"),
            win_rate=("is_profit", "mean")
        )
        .round(4)
    )

    return summary


# =====================================================
# HOUR ANALYSIS
# =====================================================

def hourly_analysis(df):

    summary = (
        df.groupby("hour")
        .agg(
            avg_pnl=("Closed_PnL", "mean"),
            trade_count=("Closed_PnL", "count"),
            win_rate=("is_profit", "mean")
        )
        .round(4)
    )

    return summary


# =====================================================
# WHALE VS RETAIL
# =====================================================

def whale_vs_retail(df):

    summary = (
        df.groupby("is_whale")
        .agg(
            avg_pnl=("Closed_PnL", "mean"),
            total_pnl=("Closed_PnL", "sum"),
            trade_count=("Closed_PnL", "count"),
            win_rate=("is_profit", "mean")
        )
        .round(4)
    )

    return summary


# =====================================================
# ELITE TRADER ALPHA
# =====================================================

def elite_trader_alpha(df):

    elite = df[
        df["is_elite"] == 1
    ]

    normal = df[
        df["is_elite"] == 0
    ]

    result = pd.DataFrame({

        "Metric": [
            "Average PnL",
            "Win Rate",
            "Average Trade Size",
            "Trade Count"
        ],

        "Elite": [

            elite["Closed_PnL"].mean(),

            elite["is_profit"].mean(),

            elite["Size_USD"].mean(),

            len(elite)
        ],

        "Normal": [

            normal["Closed_PnL"].mean(),

            normal["is_profit"].mean(),

            normal["Size_USD"].mean(),

            len(normal)
        ]
    })

    return result


# =====================================================
# SENTIMENT TRANSITION ANALYSIS
# =====================================================

def sentiment_transition(df):

    daily = (
        df.groupby("date")
        .agg(
            sentiment_score=(
                "sentiment_score",
                "first"
            ),

            daily_pnl=(
                "Closed_PnL",
                "sum"
            )
        )
        .reset_index()
        .sort_values("date")
    )

    daily["previous_sentiment"] = (
        daily["sentiment_score"]
        .shift(1)
    )

    transitions = (
        daily.groupby(
            [
                "previous_sentiment",
                "sentiment_score"
            ]
        )
        .agg(
            avg_daily_pnl=(
                "daily_pnl",
                "mean"
            ),

            days=(
                "daily_pnl",
                "count"
            )
        )
        .reset_index()
    )

    return transitions


# =====================================================
# LARGE TRADE EFFECT
# =====================================================

def large_trade_effect(df):

    summary = (
        df.groupby("large_trade")
        .agg(
            avg_pnl=("Closed_PnL", "mean"),
            total_pnl=("Closed_PnL", "sum"),
            win_rate=("is_profit", "mean")
        )
        .round(4)
    )

    return summary


# =====================================================
# PROFITABILITY BY TRADE SIZE
# =====================================================

def trade_size_analysis(df):

    df = df.copy()

    df["size_bucket"] = pd.qcut(
        df["Size_USD"],
        q=5,
        labels=[
            "Very Small",
            "Small",
            "Medium",
            "Large",
            "Very Large"
        ]
    )

    summary = (
        df.groupby("size_bucket")
        .agg(
            avg_pnl=("Closed_PnL", "mean"),
            win_rate=("is_profit", "mean"),
            trade_count=("Closed_PnL", "count")
        )
        .round(4)
    )

    return summary


# =====================================================
# CONSISTENT TRADER ANALYSIS
# =====================================================

def consistency_analysis(df):

    traders = (
        df.groupby("Account")
        .agg(
            avg_pnl=("Closed_PnL", "mean"),
            pnl_std=("Closed_PnL", "std"),
            win_rate=("is_profit", "mean")
        )
        .reset_index()
    )

    traders["consistency_score"] = (
        traders["avg_pnl"]
        /
        traders["pnl_std"]
    )

    traders = traders.replace(
        [np.inf, -np.inf],
        np.nan
    )

    traders = traders.dropna()

    return (
        traders
        .sort_values(
            "consistency_score",
            ascending=False
        )
    )


# =====================================================
# MASTER
# =====================================================

def run_advanced_analysis(df):

    return {

        "coin_analysis":
            coin_performance_analysis(df),

        "weekday_analysis":
            weekday_analysis(df),

        "hourly_analysis":
            hourly_analysis(df),

        "whale_vs_retail":
            whale_vs_retail(df),

        "elite_alpha":
            elite_trader_alpha(df),

        "sentiment_transition":
            sentiment_transition(df),

        "large_trade_effect":
            large_trade_effect(df),

        "trade_size_analysis":
            trade_size_analysis(df),

        "consistency_analysis":
            consistency_analysis(df)
    }