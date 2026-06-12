"""
Statistical Testing Module
"""

import pandas as pd
import numpy as np

from scipy.stats import (
    f_oneway,
    pearsonr,
    spearmanr,
    mannwhitneyu,
    kruskal
)

from src.config import SIGNIFICANCE_LEVEL


def run_anova_by_sentiment(df):
    """
    Test whether average PnL differs
    across sentiment categories.
    """

    sentiment_groups = []

    for sentiment in df["classification"].dropna().unique():

        pnl_values = df.loc[
            df["classification"] == sentiment,
            "Closed_PnL"
        ]

        sentiment_groups.append(
            pnl_values
        )

    stat, p_value = f_oneway(
        *sentiment_groups
    )

    return {
        "test": "ANOVA",
        "statistic": stat,
        "p_value": p_value,
        "significant": (
            p_value < SIGNIFICANCE_LEVEL
        )
    }


def run_kruskal_by_sentiment(df):
    """
    Robust alternative to ANOVA.
    Better when PnL distributions
    are skewed.
    """

    sentiment_groups = []

    for sentiment in df["classification"].dropna().unique():

        pnl_values = df.loc[
            df["classification"] == sentiment,
            "Closed_PnL"
        ]

        sentiment_groups.append(
            pnl_values
        )

    stat, p_value = kruskal(
        *sentiment_groups
    )

    return {
        "test": "Kruskal-Wallis",
        "statistic": stat,
        "p_value": p_value,
        "significant": (
            p_value < SIGNIFICANCE_LEVEL
        )
    }


def fear_vs_greed_test(df):
    """
    Compare Fear vs Greed PnL.
    """

    fear = df.loc[
        df["sentiment_group"] == "Fear",
        "Closed_PnL"
    ]

    greed = df.loc[
        df["sentiment_group"] == "Greed",
        "Closed_PnL"
    ]

    stat, p_value = mannwhitneyu(
        fear,
        greed,
        alternative="two-sided"
    )

    return {
        "test": "Fear vs Greed",
        "statistic": stat,
        "p_value": p_value,
        "significant": (
            p_value < SIGNIFICANCE_LEVEL
        )
    }


def pnl_sentiment_correlation(df):
    """
    Correlation between sentiment score
    and profitability.
    """

    corr, p_value = pearsonr(
        df["sentiment_score"],
        df["Closed_PnL"]
    )

    return {
        "test": "Pearson Correlation",
        "correlation": corr,
        "p_value": p_value,
        "significant": (
            p_value < SIGNIFICANCE_LEVEL
        )
    }


def rank_correlation(df):
    """
    Spearman rank correlation.
    More robust for non-normal data.
    """

    corr, p_value = spearmanr(
        df["sentiment_score"],
        df["Closed_PnL"]
    )

    return {
        "test": "Spearman Correlation",
        "correlation": corr,
        "p_value": p_value,
        "significant": (
            p_value < SIGNIFICANCE_LEVEL
        )
    }


def leverage_impact_test(df):
    """
    Test if large trades behave
    differently from normal trades.
    """

    large = df.loc[
        df["large_trade"] == 1,
        "Closed_PnL"
    ]

    normal = df.loc[
        df["large_trade"] == 0,
        "Closed_PnL"
    ]

    stat, p_value = mannwhitneyu(
        large,
        normal,
        alternative="two-sided"
    )

    return {
        "test": "Large Trade Impact",
        "statistic": stat,
        "p_value": p_value,
        "significant": (
            p_value < SIGNIFICANCE_LEVEL
        )
    }


def trader_tier_test(df):
    """
    Compare trader tiers.
    """

    groups = []

    tiers = (
        df["performance_tier"]
        .dropna()
        .unique()
    )

    for tier in tiers:

        pnl_values = df.loc[
            df["performance_tier"] == tier,
            "Closed_PnL"
        ]

        groups.append(
            pnl_values
        )

    stat, p_value = kruskal(
        *groups
    )

    return {
        "test": "Trader Tier Difference",
        "statistic": stat,
        "p_value": p_value,
        "significant": (
            p_value < SIGNIFICANCE_LEVEL
        )
    }


def run_all_tests(df):
    """
    Execute every statistical test.
    """

    results = []

    results.append(
        run_anova_by_sentiment(df)
    )

    results.append(
        run_kruskal_by_sentiment(df)
    )

    results.append(
        fear_vs_greed_test(df)
    )

    results.append(
        pnl_sentiment_correlation(df)
    )

    results.append(
        rank_correlation(df)
    )

    results.append(
        leverage_impact_test(df)
    )

    results.append(
        trader_tier_test(df)
    )

    return pd.DataFrame(results)