"""
Bitcoin Market Sentiment Analysis
Main Pipeline
"""

import warnings

warnings.filterwarnings("ignore")

from src.data_loader import (
    load_all_data
)

from src.preprocessing import (
    preprocess_trader_data,
    preprocess_sentiment_data,
    merge_datasets
)

from src.feature_engineering import (
    build_features
)

from src.trader_segmentation import (
    build_trader_segmentation
)

from src.sentiment_analysis import (
    run_sentiment_analysis
)

from src.risk_analysis import (
    run_risk_analysis
)

from src.statistical_tests import (
    run_all_tests
)

from src.advanced_analysis import (
    run_advanced_analysis
)

from src.visualization import (
    generate_all_visualizations
)

from src.report_generator import (
    generate_reports
)

from src.logger import (
    get_logger
)

logger = get_logger()


def main():

    logger.info(
        "=" * 60
    )

    logger.info(
        "BITCOIN SENTIMENT ANALYSIS STARTED"
    )

    logger.info(
        "=" * 60
    )

    # ====================================
    # LOAD DATA
    # ====================================

    logger.info(
        "Loading datasets..."
    )

    trader_df, sentiment_df = (
        load_all_data()
    )

    # ====================================
    # PREPROCESS
    # ====================================

    logger.info(
        "Preprocessing datasets..."
    )

    trader_df = (
        preprocess_trader_data(
            trader_df
        )
    )

    sentiment_df = (
        preprocess_sentiment_data(
            sentiment_df
        )
    )

    # ====================================
    # MERGE
    # ====================================

    logger.info(
        "Merging datasets..."
    )

    merged_df = (
        merge_datasets(
            trader_df,
            sentiment_df
        )
    )

    logger.info(
        f"Merged Shape: {merged_df.shape}"
    )

    # ====================================
    # FEATURE ENGINEERING
    # ====================================

    logger.info(
        "Generating features..."
    )

    merged_df = (
        build_features(
            merged_df
        )
    )

    # ====================================
    # TRADER SEGMENTATION
    # ====================================

    logger.info(
        "Building trader profiles..."
    )

    merged_df, trader_profiles = (
        build_trader_segmentation(
            merged_df
        )
    )

    logger.info(
        f"Trader Profiles: {len(trader_profiles)}"
    )

    # ====================================
    # SENTIMENT ANALYSIS
    # ====================================

    logger.info(
        "Running sentiment analysis..."
    )

    sentiment_results = (
        run_sentiment_analysis(
            merged_df
        )
    )

    # ====================================
    # RISK ANALYSIS
    # ====================================

    logger.info(
        "Running risk analysis..."
    )

    risk_results = (
        run_risk_analysis(
            merged_df
        )
    )

    # ====================================
    # STATISTICAL TESTS
    # ====================================

    logger.info(
        "Running statistical tests..."
    )

    statistical_results = (
        run_all_tests(
            merged_df
        )
    )

    # ====================================
    # ADVANCED ANALYSIS
    # ====================================

    logger.info(
        "Running advanced analysis..."
    )

    advanced_results = (
        run_advanced_analysis(
            merged_df
        )
    )

    # ====================================
    # VISUALIZATIONS
    # ====================================

    logger.info(
        "Generating visualizations..."
    )

    generate_all_visualizations(
        merged_df,
        trader_profiles
    )

    # ====================================
    # REPORTS
    # ====================================

    logger.info(
        "Generating reports..."
    )

    generate_reports(
        merged_df,
        trader_profiles,
        sentiment_results,
        statistical_results,
        risk_results
    )

    # ====================================
    # CONSOLE SUMMARY
    # ====================================

    print("\n")

    print("=" * 70)
    print("EXECUTIVE SUMMARY")
    print("=" * 70)

    print(
        sentiment_results[
            "sentiment_summary"
        ]
    )

    print("\n")

    print("=" * 70)
    print("STATISTICAL TEST RESULTS")
    print("=" * 70)

    print(
        statistical_results
    )

    print("\n")

    print("=" * 70)
    print("TOP 10 TRADERS")
    print("=" * 70)

    print(
        trader_profiles
        .sort_values(
            "total_pnl",
            ascending=False
        )
        .head(10)
    )

    print("\n")

    print("=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)

    for insight in (
        sentiment_results[
            "insights"
        ]
    ):
        print(
            f"• {insight}"
        )

    logger.info(
        "=" * 60
    )

    logger.info(
        "ANALYSIS COMPLETED SUCCESSFULLY"
    )

    logger.info(
        "=" * 60
    )


if __name__ == "__main__":

    main()