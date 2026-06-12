"""
Trader Segmentation Module
"""

import numpy as np
import pandas as pd

from src.config import (
    TOP_TRADER_PERCENTILE,
    BOTTOM_TRADER_PERCENTILE
)


def build_trader_profiles(df):
    """
    Create trader-level performance metrics.
    """

    trader_profiles = (
    df.groupby("Account")
    .agg(
        total_pnl=("Closed_PnL", "sum"),

        net_pnl=("net_pnl", "sum"),

        avg_pnl=("Closed_PnL", "mean"),

        median_pnl=("Closed_PnL", "median"),

        pnl_std=("Closed_PnL", "std"),

        trade_count=("Closed_PnL", "count"),

        avg_trade_size=("Size_USD", "mean"),

        total_volume=("Size_USD", "sum"),

        win_rate=("is_profit", "mean"),

        avg_fee=("Fee", "mean")
    )
    .reset_index()
)

    trader_profiles["pnl_std"] = (
        trader_profiles["pnl_std"]
        .fillna(0)
    )

    return trader_profiles


def assign_performance_tiers(trader_profiles):
    """
    Divide traders into performance buckets.
    """

    trader_profiles = trader_profiles.copy()

    top_cutoff = trader_profiles["total_pnl"].quantile(
        TOP_TRADER_PERCENTILE
    )

    bottom_cutoff = trader_profiles["total_pnl"].quantile(
        BOTTOM_TRADER_PERCENTILE
    )

    def classify(pnl):

        if pnl >= top_cutoff:
            return "Top Traders"

        if pnl <= bottom_cutoff:
            return "Bottom Traders"

        return "Average Traders"

    trader_profiles["performance_tier"] = (
        trader_profiles["total_pnl"]
        .apply(classify)
    )

    return trader_profiles


def identify_whales(trader_profiles):
    """
    Detect high-volume traders.
    """

    trader_profiles = trader_profiles.copy()

    whale_cutoff = (
        trader_profiles["total_volume"]
        .quantile(0.95)
    )

    trader_profiles["is_whale"] = (
        trader_profiles["total_volume"]
        >= whale_cutoff
    ).astype(int)

    return trader_profiles


def identify_high_frequency_traders(
        trader_profiles
):
    """
    Detect traders with unusually high activity.
    """

    trader_profiles = trader_profiles.copy()

    frequency_cutoff = (
        trader_profiles["trade_count"]
        .quantile(0.95)
    )

    trader_profiles["is_high_frequency"] = (
        trader_profiles["trade_count"]
        >= frequency_cutoff
    ).astype(int)

    return trader_profiles


def identify_consistent_traders(
        trader_profiles
):
    """
    Traders with high win rate and positive pnl.
    """

    trader_profiles = trader_profiles.copy()

    trader_profiles["is_consistent"] = (
        (trader_profiles["win_rate"] >= 0.60)
        &
        (trader_profiles["total_pnl"] > 0)
    ).astype(int)

    return trader_profiles


def identify_elite_traders(
        trader_profiles
):
    """
    Elite = top pnl + high win rate.
    """

    trader_profiles = trader_profiles.copy()

    pnl_cutoff = (
    trader_profiles["total_pnl"]
    .quantile(0.80)
)

    winrate_cutoff = (
    trader_profiles["win_rate"]
    .quantile(0.75)
)

    trader_profiles["is_elite"] = (
        (trader_profiles["total_pnl"] >= pnl_cutoff)
        &
        (trader_profiles["win_rate"] >= winrate_cutoff)
    ).astype(int)

    return trader_profiles


def merge_profiles(
        trades_df,
        trader_profiles
):
    """
    Merge trader metrics back into trade dataset.
    """

    merge_cols = [
        "Account",
        "performance_tier",
        "is_whale",
        "is_high_frequency",
        "is_consistent",
        "is_elite",
        "win_rate",
        "trade_count",
        "total_pnl"
    ]

    return trades_df.merge(
        trader_profiles[merge_cols],
        on="Account",
        how="left"
    )


def generate_top_traders(
        trader_profiles,
        n=20
):
    """
    Return top traders leaderboard.
    """

    return (
        trader_profiles
        .sort_values(
            "total_pnl",
            ascending=False
        )
        .head(n)
    )


def build_trader_segmentation(df):
    """
    Full trader segmentation pipeline.
    """

    profiles = build_trader_profiles(df)

    profiles = assign_performance_tiers(
        profiles
    )

    profiles = identify_whales(
        profiles
    )

    profiles = identify_high_frequency_traders(
        profiles
    )

    profiles = identify_consistent_traders(
        profiles
    )

    profiles = identify_elite_traders(
        profiles
    )

    enriched_df = merge_profiles(
        df,
        profiles
    )

    return enriched_df, profiles