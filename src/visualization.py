"""
Visualization Module
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from src.config import (
    FIGURES_DIR,
    FIG_DPI,
    SENTIMENT_ORDER
)

plt.style.use("default")
sns.set_theme(style="whitegrid")


def save_plot(name):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}.png",
        dpi=FIG_DPI,
        bbox_inches="tight"
    )

    plt.close()


# ====================================================
# 1. Sentiment Distribution
# ====================================================

def sentiment_distribution(df):

    plt.figure(figsize=(10, 6))

    counts = (
        df["classification"]
        .value_counts()
        .reindex(SENTIMENT_ORDER)
    )

    plt.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%"
    )

    plt.title(
        "Market Sentiment Distribution"
    )

    save_plot(
        "sentiment_distribution"
    )


# ====================================================
# 2. PnL Distribution
# ====================================================

def pnl_distribution(df):

    plt.figure(figsize=(12, 6))

    plt.hist(
        df["Closed_PnL"],
        bins=100
    )

    plt.title(
        "Closed PnL Distribution"
    )

    plt.xlabel(
        "Closed PnL"
    )

    plt.ylabel(
        "Frequency"
    )

    save_plot(
        "pnl_distribution"
    )


# ====================================================
# 3. Win Rate by Sentiment
# ====================================================

def win_rate_by_sentiment(df):

    data = (
        df.groupby("classification")
        ["is_profit"]
        .mean()
        .reindex(SENTIMENT_ORDER)
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=data.index,
        y=data.values
    )

    plt.title(
        "Win Rate by Sentiment"
    )

    plt.ylabel(
        "Win Rate"
    )

    plt.xticks(rotation=45)

    save_plot(
        "win_rate_by_sentiment"
    )


# ====================================================
# 4. Average PnL by Sentiment
# ====================================================

def pnl_by_sentiment(df):

    data = (
        df.groupby("classification")
        ["Closed_PnL"]
        .mean()
        .reindex(SENTIMENT_ORDER)
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=data.index,
        y=data.values
    )

    plt.title(
        "Average PnL by Sentiment"
    )

    plt.xticks(rotation=45)

    save_plot(
        "avg_pnl_by_sentiment"
    )


# ====================================================
# 5. Boxplot
# ====================================================

def pnl_boxplot(df):

    plt.figure(figsize=(12, 6))

    sns.boxplot(
        data=df,
        x="classification",
        y="Closed_PnL",
        order=SENTIMENT_ORDER
    )

    plt.ylim(-500, 500)

    plt.xticks(rotation=45)

    plt.title(
        "PnL Distribution by Sentiment"
    )

    save_plot(
        "pnl_boxplot"
    )


# ====================================================
# 6. Correlation Heatmap
# ====================================================

def correlation_heatmap(df):

    cols = [
        "sentiment_score",
        "Closed_PnL",
        "Size_USD",
        "net_pnl",
        "fee_ratio"
    ]

    available = [
        c for c in cols
        if c in df.columns
    ]

    corr = (
        df[available]
        .corr()
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        center=0
    )

    plt.title(
        "Correlation Matrix"
    )

    save_plot(
        "correlation_heatmap"
    )


# ====================================================
# 7. Fear vs Greed
# ====================================================

def fear_vs_greed(df):

    summary = (
        df.groupby("sentiment_group")
        .agg(
            avg_pnl=("Closed_PnL", "mean")
        )
    )

    plt.figure(figsize=(8, 5))

    sns.barplot(
        x=summary.index,
        y=summary["avg_pnl"]
    )

    plt.title(
        "Fear vs Greed Performance"
    )

    save_plot(
        "fear_vs_greed"
    )


# ====================================================
# 8. Trader Tier Heatmap
# ====================================================

def trader_tier_heatmap(df):

    pivot = (
        df.groupby(
            [
                "performance_tier",
                "classification"
            ]
        )["Closed_PnL"]
        .mean()
        .unstack()
    )

    plt.figure(figsize=(12, 6))

    sns.heatmap(
        pivot,
        annot=True,
        cmap="RdYlGn",
        center=0
    )

    plt.title(
        "Trader Tier vs Sentiment"
    )

    save_plot(
        "trader_tier_heatmap"
    )


# ====================================================
# 9. Coin Heatmap
# ====================================================

def coin_heatmap(df):

    top_coins = (
        df["Coin"]
        .value_counts()
        .head(10)
        .index
    )

    temp = df[
        df["Coin"].isin(top_coins)
    ]

    pivot = (
        temp.groupby(
            [
                "Coin",
                "classification"
            ]
        )["Closed_PnL"]
        .mean()
        .unstack()
    )

    plt.figure(figsize=(14, 8))

    sns.heatmap(
        pivot,
        annot=True,
        cmap="RdYlGn",
        center=0
    )

    plt.title(
        "Coin Performance by Sentiment"
    )

    save_plot(
        "coin_heatmap"
    )


# ====================================================
# 10. Daily PnL Trend
# ====================================================

def daily_pnl_trend(df):

    daily = (
        df.groupby("date")
        ["Closed_PnL"]
        .sum()
        .reset_index()
    )

    plt.figure(figsize=(14, 6))

    plt.plot(
        daily["date"],
        daily["Closed_PnL"]
    )

    plt.title(
        "Daily Total PnL"
    )

    save_plot(
        "daily_pnl_trend"
    )


# ====================================================
# 11. Drawdown Curve
# ====================================================

def drawdown_curve(df):

    pnl = (
        df["Closed_PnL"]
        .fillna(0)
        .cumsum()
    )

    peak = pnl.cummax()

    drawdown = pnl - peak

    plt.figure(figsize=(12, 6))

    plt.plot(drawdown)

    plt.title(
        "Drawdown Curve"
    )

    save_plot(
        "drawdown_curve"
    )


# ====================================================
# 12. Risk Return Scatter
# ====================================================

def risk_return_scatter(profiles):

    if "pnl_std" not in profiles.columns:
        print(
            "Skipping risk-return scatter."
        )
        return

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=profiles,
        x="pnl_std",
        y="total_pnl",
        size="trade_count",
        alpha=0.7
    )

    plt.title(
        "Risk vs Return"
    )

    save_plot(
        "risk_return_scatter"
    )


# ====================================================
# 13. Top Traders
# ====================================================

def top_traders_chart(profiles):

    top = (
        profiles
        .sort_values(
            "total_pnl",
            ascending=False
        )
        .head(20)
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        y=top["Account"],
        x=top["total_pnl"]
    )

    plt.title(
        "Top 20 Traders"
    )

    save_plot(
        "top_traders"
    )


# ====================================================
# 14. Whale Comparison
# ====================================================

def whale_comparison(df):

    summary = (
        df.groupby("is_whale")
        .agg(
            avg_pnl=("Closed_PnL", "mean"),
            win_rate=("is_profit", "mean")
        )
    )

    summary.plot(
        kind="bar",
        figsize=(10, 5)
    )

    plt.title(
        "Whales vs Normal Traders"
    )

    save_plot(
        "whale_comparison"
    )


# ====================================================
# 15. Tail Risk
# ====================================================

def tail_risk_plot(df):

    losses = (
        df[df["Closed_PnL"] < 0]
        ["Closed_PnL"]
    )

    plt.figure(figsize=(10, 6))

    sns.histplot(
        losses,
        bins=100
    )

    plt.title(
        "Loss Distribution"
    )

    save_plot(
        "tail_risk"
    )


# ====================================================
# MASTER
# ====================================================

def generate_all_visualizations(
    df,
    trader_profiles
):

    sentiment_distribution(df)

    pnl_distribution(df)

    win_rate_by_sentiment(df)

    pnl_by_sentiment(df)

    pnl_boxplot(df)

    correlation_heatmap(df)

    fear_vs_greed(df)

    trader_tier_heatmap(df)

    coin_heatmap(df)

    daily_pnl_trend(df)

    drawdown_curve(df)

    risk_return_scatter(
        trader_profiles
    )

    top_traders_chart(
        trader_profiles
    )

    whale_comparison(df)

    tail_risk_plot(df)

    print(
        "All visualizations generated."
    )