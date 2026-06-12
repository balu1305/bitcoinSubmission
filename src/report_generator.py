"""
Report Generation Module
"""

import pandas as pd

from datetime import datetime

from src.config import (
    REPORTS_DIR,
    EXPORTS_DIR
)


# =====================================================
# CSV EXPORTS
# =====================================================

def export_trader_profiles(
    trader_profiles
):

    trader_profiles.to_csv(
        EXPORTS_DIR /
        "trader_profiles.csv",
        index=False
    )


def export_top_traders(
    trader_profiles,
    top_n=20
):

    top = (
        trader_profiles
        .sort_values(
            "total_pnl",
            ascending=False
        )
        .head(top_n)
    )

    top.to_csv(
        EXPORTS_DIR /
        "top_traders.csv",
        index=False
    )


def export_statistical_results(
    statistical_results
):

    statistical_results.to_csv(
        EXPORTS_DIR /
        "statistical_tests.csv",
        index=False
    )


def export_sentiment_summary(
    sentiment_summary
):

    sentiment_summary.to_csv(
        EXPORTS_DIR /
        "sentiment_summary.csv"
    )


def export_risk_summary(
    risk_summary
):

    risk_summary.to_csv(
        EXPORTS_DIR /
        "risk_summary.csv",
        index=False
    )


# =====================================================
# EXECUTIVE SUMMARY
# =====================================================

def create_executive_summary(
    df,
    trader_profiles,
    sentiment_results
):

    pnl_by_sentiment = (
        df.groupby("classification")
        ["Closed_PnL"]
        .mean()
    )

    win_rates = (
        df.groupby("classification")
        ["is_profit"]
        .mean()
    )

    best_sentiment = (
        pnl_by_sentiment.idxmax()
    )

    worst_sentiment = (
        pnl_by_sentiment.idxmin()
    )

    highest_win_rate = (
        win_rates.idxmax()
    )

    total_trades = len(df)

    total_traders = (
        df["Account"]
        .nunique()
    )

    total_pnl = (
        df["Closed_PnL"]
        .sum()
    )

    summary = f"""
BITCOIN MARKET SENTIMENT
AND TRADER PERFORMANCE ANALYSIS

Generated:
{datetime.now()}

========================================================

DATA OVERVIEW

Total Trades:
{total_trades:,}

Unique Traders:
{total_traders:,}

Aggregate PnL:
${total_pnl:,.2f}

========================================================

KEY FINDINGS

1. Best Performing Sentiment:
{best_sentiment}

Average PnL:
${pnl_by_sentiment.max():.2f}

--------------------------------------------------------

2. Worst Performing Sentiment:
{worst_sentiment}

Average PnL:
${pnl_by_sentiment.min():.2f}

--------------------------------------------------------

3. Highest Win Rate:
{highest_win_rate}

Win Rate:
{win_rates.max():.2%}

========================================================

STRATEGIC INSIGHTS

• Market sentiment influences trader behavior.

• Certain sentiment regimes generate
  significantly different profitability.

• Top traders behave differently from
  average traders.

• Large-volume traders display unique
  risk-return characteristics.

========================================================

END OF REPORT
"""

    return summary


# =====================================================
# DETAILED INSIGHTS
# =====================================================

def create_insights_report(
    sentiment_results
):

    insights = sentiment_results[
        "insights"
    ]

    report = []

    report.append(
        "AUTOMATED INSIGHTS\n"
    )

    report.append(
        "=" * 50 + "\n"
    )

    for idx, insight in enumerate(
        insights,
        start=1
    ):

        report.append(
            f"{idx}. {insight}\n"
        )

    return "".join(report)


# =====================================================
# SAVE REPORTS
# =====================================================

def save_text_report(
    filename,
    content
):

    with open(
        REPORTS_DIR / filename,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(content)


# =====================================================
# MASTER REPORT FUNCTION
# =====================================================

def generate_reports(
    df,
    trader_profiles,
    sentiment_results,
    statistical_results,
    risk_results
):

    # --------------------------
    # CSV Exports
    # --------------------------

    export_trader_profiles(
        trader_profiles
    )

    export_top_traders(
        trader_profiles
    )

    export_statistical_results(
        statistical_results
    )

    export_sentiment_summary(
        sentiment_results[
            "sentiment_summary"
        ]
    )

    export_risk_summary(
        risk_results[
            "risk_summary"
        ]
    )

    # --------------------------
    # Executive Summary
    # --------------------------

    executive_summary = (
        create_executive_summary(
            df,
            trader_profiles,
            sentiment_results
        )
    )

    save_text_report(
        "executive_summary.txt",
        executive_summary
    )

    # --------------------------
    # Insights
    # --------------------------

    insights_report = (
        create_insights_report(
            sentiment_results
        )
    )

    save_text_report(
        "automated_insights.txt",
        insights_report
    )

    print(
        "Reports generated successfully."
    )