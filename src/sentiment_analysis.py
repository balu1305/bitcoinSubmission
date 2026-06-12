"""
Sentiment Analysis Module
"""

import numpy as np
import pandas as pd

from src.config import SENTIMENT_ORDER


def sentiment_summary(df):
    """
    Comprehensive sentiment summary.
    """

    summary = (
        df.groupby("classification")
        .agg(
            trade_count=("Closed_PnL", "count"),
            total_pnl=("Closed_PnL", "sum"),
            avg_pnl=("Closed_PnL", "mean"),
            median_pnl=("Closed_PnL", "median"),
            pnl_std=("Closed_PnL", "std"),
            win_rate=("is_profit", "mean"),
            avg_trade_size=("Size_USD", "mean"),
            total_volume=("Size_USD", "sum"),
            avg_fee=("Fee", "mean"),
            avg_net_pnl=("net_pnl", "mean")
        )
        .round(4)
    )

    summary = (
        summary.reindex(
            SENTIMENT_ORDER
        )
    )

    return summary


def risk_adjusted_returns(df):
    """
    Sharpe-like ratio for each sentiment.
    """

    risk_metrics = (
        df.groupby("classification")
        .agg(
            mean_pnl=("Closed_PnL", "mean"),
            pnl_std=("Closed_PnL", "std")
        )
    )

    risk_metrics["risk_adjusted_return"] = (
        risk_metrics["mean_pnl"]
        /
        risk_metrics["pnl_std"]
    )

    risk_metrics = risk_metrics.round(4)

    return risk_metrics


def fear_vs_greed_summary(df):
    """
    Collapse sentiment into
    Fear / Neutral / Greed.
    """

    summary = (
        df.groupby("sentiment_group")
        .agg(
            trade_count=("Closed_PnL", "count"),
            total_pnl=("Closed_PnL", "sum"),
            avg_pnl=("Closed_PnL", "mean"),
            win_rate=("is_profit", "mean"),
            avg_trade_size=("Size_USD", "mean"),
            avg_net_pnl=("net_pnl", "mean")
        )
        .round(4)
    )

    return summary


def sentiment_trade_behavior(df):
    """
    Trading behaviour by sentiment.
    """

    behavior = (
        df.groupby(
            [
                "classification",
                "Side"
            ]
        )
        .agg(
            trade_count=("Closed_PnL", "count"),
            avg_pnl=("Closed_PnL", "mean"),
            win_rate=("is_profit", "mean"),
            avg_size=("Size_USD", "mean")
        )
        .round(4)
    )

    return behavior


def elite_trader_sentiment(df):
    """
    Analyze elite trader behaviour.
    """

    elite = df[
        df["is_elite"] == 1
    ]

    summary = (
        elite.groupby("classification")
        .agg(
            total_pnl=("Closed_PnL", "sum"),
            avg_pnl=("Closed_PnL", "mean"),
            win_rate=("is_profit", "mean")
        )
        .round(4)
    )

    return summary


def whale_sentiment_analysis(df):
    """
    Analyze whale traders.
    """

    whales = df[
        df["is_whale"] == 1
    ]

    summary = (
        whales.groupby("classification")
        .agg(
            trade_count=("Closed_PnL", "count"),
            total_pnl=("Closed_PnL", "sum"),
            avg_pnl=("Closed_PnL", "mean"),
            win_rate=("is_profit", "mean")
        )
        .round(4)
    )

    return summary


def coin_sentiment_performance(df):
    """
    Coin performance under sentiment.
    """

    summary = (
        df.groupby(
            [
                "Coin",
                "classification"
            ]
        )
        .agg(
            avg_pnl=("Closed_PnL", "mean"),
            win_rate=("is_profit", "mean")
        )
        .round(4)
    )

    return summary


def daily_sentiment_performance(df):
    """
    Daily performance trends.
    """

    daily = (
        df.groupby(
            [
                "date",
                "classification"
            ]
        )
        .agg(
            total_pnl=("Closed_PnL", "sum"),
            trade_count=("Closed_PnL", "count"),
            avg_pnl=("Closed_PnL", "mean")
        )
        .reset_index()
    )

    return daily


def sentiment_leaderboard(df):
    """
    Rank sentiments by profitability.
    """

    leaderboard = (
        df.groupby("classification")
        .agg(
            avg_pnl=("Closed_PnL", "mean"),
            total_pnl=("Closed_PnL", "sum"),
            win_rate=("is_profit", "mean")
        )
        .sort_values(
            "avg_pnl",
            ascending=False
        )
        .round(4)
    )

    return leaderboard


def generate_sentiment_insights(df):
    """
    Auto-generate key findings.
    """

    insights = []

    pnl_summary = (
        df.groupby("classification")
        ["Closed_PnL"]
        .mean()
    )

    win_summary = (
        df.groupby("classification")
        ["is_profit"]
        .mean()
    )

    best_sentiment = pnl_summary.idxmax()
    worst_sentiment = pnl_summary.idxmin()

    best_win = win_summary.idxmax()
    worst_win = win_summary.idxmin()

    insights.append(
        f"Best average PnL observed during {best_sentiment}"
    )

    insights.append(
        f"Worst average PnL observed during {worst_sentiment}"
    )

    insights.append(
        f"Highest win rate observed during {best_win}"
    )

    insights.append(
        f"Lowest win rate observed during {worst_win}"
    )

    return insights


def run_sentiment_analysis(df):
    """
    Master sentiment pipeline.
    """

    return {
        "sentiment_summary":
            sentiment_summary(df),

        "risk_adjusted_returns":
            risk_adjusted_returns(df),

        "fear_vs_greed":
            fear_vs_greed_summary(df),

        "trade_behavior":
            sentiment_trade_behavior(df),

        "elite_analysis":
            elite_trader_sentiment(df),

        "whale_analysis":
            whale_sentiment_analysis(df),

        "coin_analysis":
            coin_sentiment_performance(df),

        "daily_analysis":
            daily_sentiment_performance(df),

        "leaderboard":
            sentiment_leaderboard(df),

        "insights":
            generate_sentiment_insights(df)
    }