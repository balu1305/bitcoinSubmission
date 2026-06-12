"""
Risk Analysis Module
"""

import numpy as np
import pandas as pd


def calculate_profit_factor(df):
    """
    Profit Factor =
    Gross Profit / Gross Loss
    """

    gross_profit = (
        df.loc[
            df["Closed_PnL"] > 0,
            "Closed_PnL"
        ]
        .sum()
    )

    gross_loss = abs(
        df.loc[
            df["Closed_PnL"] < 0,
            "Closed_PnL"
        ]
        .sum()
    )

    if gross_loss == 0:
        return np.nan

    return gross_profit / gross_loss


def calculate_expectancy(df):
    """
    Trading expectancy.
    """

    win_rate = (
        df["is_profit"]
        .mean()
    )

    avg_win = (
        df.loc[
            df["Closed_PnL"] > 0,
            "Closed_PnL"
        ]
        .mean()
    )

    avg_loss = (
        df.loc[
            df["Closed_PnL"] < 0,
            "Closed_PnL"
        ]
        .mean()
    )

    if pd.isna(avg_win):
        avg_win = 0

    if pd.isna(avg_loss):
        avg_loss = 0

    expectancy = (
        win_rate * avg_win
    ) + (
        (1 - win_rate) * avg_loss
    )

    return expectancy


def calculate_drawdown(df):
    """
    Portfolio-style drawdown.
    """

    pnl_series = (
        df["Closed_PnL"]
        .fillna(0)
        .cumsum()
    )

    rolling_peak = (
        pnl_series.cummax()
    )

    drawdown = (
        pnl_series
        -
        rolling_peak
    )

    max_drawdown = (
        drawdown.min()
    )

    return max_drawdown


def sentiment_risk_profile(df):
    """
    Risk metrics by sentiment.
    """

    profiles = []

    for sentiment in (
        df["classification"]
        .dropna()
        .unique()
    ):

        temp = df[
            df["classification"]
            == sentiment
        ]

        profile = {
            "classification":
                sentiment,

            "trade_count":
                len(temp),

            "avg_pnl":
                temp["Closed_PnL"].mean(),

            "median_pnl":
                temp["Closed_PnL"].median(),

            "std_pnl":
                temp["Closed_PnL"].std(),

            "win_rate":
                temp["is_profit"].mean(),

            "profit_factor":
                calculate_profit_factor(
                    temp
                ),

            "expectancy":
                calculate_expectancy(
                    temp
                )
        }

        profiles.append(
            profile
        )

    return pd.DataFrame(
        profiles
    )


def loss_distribution(df):
    """
    Loss severity analysis.
    """

    losses = df[
        df["Closed_PnL"] < 0
    ]

    summary = {
        "total_losing_trades":
            len(losses),

        "avg_loss":
            losses["Closed_PnL"].mean(),

        "median_loss":
            losses["Closed_PnL"].median(),

        "worst_trade":
            losses["Closed_PnL"].min(),

        "loss_std":
            losses["Closed_PnL"].std()
    }

    return pd.DataFrame(
        [summary]
    )


def large_trade_risk(df):
    """
    Analyze large trades separately.
    """

    large = df[
        df["large_trade"] == 1
    ]

    normal = df[
        df["large_trade"] == 0
    ]

    comparison = pd.DataFrame({

        "Metric": [
            "Trade Count",
            "Average PnL",
            "Win Rate",
            "Profit Factor"
        ],

        "Large Trades": [

            len(large),

            large["Closed_PnL"]
            .mean(),

            large["is_profit"]
            .mean(),

            calculate_profit_factor(
                large
            )
        ],

        "Normal Trades": [

            len(normal),

            normal["Closed_PnL"]
            .mean(),

            normal["is_profit"]
            .mean(),

            calculate_profit_factor(
                normal
            )
        ]
    })

    return comparison


def trader_risk_profiles(df):
    """
    Risk profile at trader level.
    """

    profiles = (
        df.groupby("Account")
        .agg(
            total_pnl=(
                "Closed_PnL",
                "sum"
            ),

            avg_pnl=(
                "Closed_PnL",
                "mean"
            ),

            pnl_std=(
                "Closed_PnL",
                "std"
            ),

            trade_count=(
                "Closed_PnL",
                "count"
            ),

            win_rate=(
                "is_profit",
                "mean"
            )
        )
        .reset_index()
    )

    profiles["risk_adjusted_score"] = (
        profiles["avg_pnl"]
        /
        profiles["pnl_std"]
    )

    return profiles


def tail_risk_analysis(df):
    """
    Extreme losses.
    """

    q01 = (
        df["Closed_PnL"]
        .quantile(0.01)
    )

    q05 = (
        df["Closed_PnL"]
        .quantile(0.05)
    )

    tail = {

        "1_percent_var": q01,

        "5_percent_var": q05,

        "extreme_loss_count":
            (
                df["Closed_PnL"]
                < q01
            ).sum()
    }

    return pd.DataFrame(
        [tail]
    )


def risk_return_summary(df):
    """
    Overall risk-return metrics.
    """

    summary = {

        "total_trades":
            len(df),

        "avg_pnl":
            df["Closed_PnL"]
            .mean(),

        "median_pnl":
            df["Closed_PnL"]
            .median(),

        "std_pnl":
            df["Closed_PnL"]
            .std(),

        "win_rate":
            df["is_profit"]
            .mean(),

        "profit_factor":
            calculate_profit_factor(
                df
            ),

        "expectancy":
            calculate_expectancy(
                df
            ),

        "max_drawdown":
            calculate_drawdown(
                df
            )
    }

    return pd.DataFrame(
        [summary]
    )


def run_risk_analysis(df):
    """
    Master risk pipeline.
    """

    return {

        "risk_summary":
            risk_return_summary(df),

        "sentiment_risk":
            sentiment_risk_profile(df),

        "loss_distribution":
            loss_distribution(df),

        "large_trade_risk":
            large_trade_risk(df),

        "trader_risk_profiles":
            trader_risk_profiles(df),

        "tail_risk":
            tail_risk_analysis(df)
    }