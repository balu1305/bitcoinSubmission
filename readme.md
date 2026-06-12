# Bitcoin Market Sentiment and Trader Performance Analysis

An end-to-end exploratory analytics project that studies how Bitcoin market
sentiment relates to trader profitability, behavior, and risk. The pipeline
combines historical Hyperliquid trades with the Bitcoin Fear and Greed Index,
engineers trade and trader-level features, performs statistical tests, segments
traders, and generates reports, CSV exports, and publication-ready charts.

## Project Objective

The analysis is designed to answer the following questions:

- Does trader profitability change across Fear and Greed regimes?
- Which market sentiment produces the highest average PnL and win rate?
- Are differences in PnL across sentiment categories statistically significant?
- How do top, average, bottom, elite, high-frequency, and whale traders behave?
- Do large trades have a measurably different PnL distribution?
- What risk-return characteristics are visible at portfolio and trader level?
- How do coin, weekday, hour, trade size, and sentiment transitions affect results?

## Key Results

The current generated outputs contain **35,864 matched trades** from **32 unique
traders**, with an aggregate closed PnL of **$3,624,808.47**.

| Metric | Result |
|---|---:|
| Best sentiment by average PnL | Extreme Greed |
| Extreme Greed average PnL | $205.82 |
| Worst sentiment by average PnL | Extreme Fear |
| Extreme Fear average PnL | $1.89 |
| Highest win rate | Extreme Greed, 55.33% |
| Overall average PnL per trade | $101.07 |
| Overall win rate | 42.86% |
| Profit factor | 6.00 |
| Maximum observed drawdown | -$175,611.00 |

### Performance by Sentiment

| Sentiment | Trades | Total PnL | Average PnL | Win Rate |
|---|---:|---:|---:|---:|
| Extreme Fear | 2,326 | $4,399.94 | $1.89 | 29.28% |
| Fear | 13,869 | $1,779,225.58 | $128.29 | 38.18% |
| Neutral | 2,756 | $74,656.74 | $27.09 | 49.49% |
| Greed | 11,292 | $609,632.53 | $53.99 | 43.57% |
| Extreme Greed | 5,621 | $1,156,893.68 | $205.82 | 55.33% |

The results indicate that sentiment regimes are associated with different
trading outcomes. However, correlation effect sizes are small, so sentiment
should be interpreted as one contextual feature rather than a standalone
trading signal.

### Statistical Findings

All tests use a significance level of `0.05`.

| Test | Result | Interpretation |
|---|---:|---|
| ANOVA | p = 6.62e-15 | Mean PnL differs across sentiment groups |
| Kruskal-Wallis | p = 3.00e-145 | PnL distributions differ across sentiment groups |
| Fear vs Greed Mann-Whitney U | p = 1.38e-68 | Fear and Greed PnL distributions differ |
| Pearson correlation | r = 0.0119, p = 0.0245 | Statistically significant but negligible linear relationship |
| Spearman correlation | rho = 0.1214, p = 9.66e-118 | Weak positive monotonic relationship |
| Large trade impact | p = 1.01e-33 | Large and normal trades have different PnL distributions |
| Trader tier difference | p = 7.80e-51 | Performance tiers have different PnL distributions |

Statistical significance does not automatically imply practical or causal
significance. The large sample size can make small effects statistically
detectable.

## Visual Analysis

### Average PnL by Market Sentiment

![Average PnL by sentiment](outputs/figures/avg_pnl_by_sentiment.png)

### Win Rate by Market Sentiment

![Win rate by sentiment](outputs/figures/win_rate_by_sentiment.png)

### Trader Tier and Sentiment

![Trader tier heatmap](outputs/figures/trader_tier_heatmap.png)

### Risk and Return

![Risk-return scatter plot](outputs/figures/risk_return_scatter.png)

## Analysis Pipeline

The project executes the following workflow:

1. Load historical trader and Fear and Greed datasets.
2. Clean column names, convert numeric fields, and parse timestamps.
3. Join trades to daily sentiment using the trade date.
4. Engineer profitability, fee, trade-size, time, and risk features.
5. Aggregate account-level trader profiles.
6. Segment traders into performance tiers and behavioral categories.
7. Analyze PnL, win rate, volume, and risk across sentiment regimes.
8. Run parametric and non-parametric statistical tests.
9. Perform coin, time, whale, elite, trade-size, and transition analysis.
10. Generate charts, CSV exports, automated insights, and an executive summary.

## Trader Segmentation

Trader profiles include total and net PnL, average and median PnL, PnL
volatility, trade count, volume, win rate, and fees.

| Segment | Definition |
|---|---|
| Top Traders | Total PnL at or above the 90th percentile |
| Bottom Traders | Total PnL at or below the 10th percentile |
| Average Traders | Traders between the top and bottom thresholds |
| Whales | Total volume at or above the 95th percentile |
| High Frequency | Trade count at or above the 95th percentile |
| Consistent | Win rate of at least 60% and positive total PnL |
| Elite | At least the 80th PnL percentile and 75th win-rate percentile |

## Engineered Features

The pipeline creates:

- Profit and loss flags
- Absolute and fee-adjusted net PnL
- PnL per dollar traded
- Fee-to-size ratio
- Large-trade and huge-trade flags using the 75th and 95th percentiles
- High-risk trade flags using the 90th size percentile
- Extreme-loss flags using the 10th PnL percentile
- Fear, Neutral, and Greed grouped sentiment labels
- Year, month, day, weekday, and hour features

## Project Structure

```text
bitcoinSubmission/
|-- data/
|   |-- historical_data.csv
|   `-- fear_greed_index.csv
|-- outputs/
|   |-- exports/
|   |-- figures/
|   `-- reports/
|-- src/
|   |-- advanced_analysis.py
|   |-- config.py
|   |-- data_loader.py
|   |-- feature_engineering.py
|   |-- logger.py
|   |-- preprocessing.py
|   |-- report_generator.py
|   |-- risk_analysis.py
|   |-- sentiment_analysis.py
|   |-- statistical_tests.py
|   |-- trader_segmentation.py
|   `-- visualization.py
|-- main.py
|-- requirements.txt
`-- readme.md
```

## Setup

### Requirements

- Python 3.10 or later
- `pip`

### Install Dependencies

From the `bitcoinSubmission` directory:

```powershell
python -m pip install -r requirements.txt
```

On the system used to generate the current outputs, the matching Python 3.12
interpreter can be used explicitly:

```powershell
& "C:\Users\tatta\AppData\Local\Programs\Python\Python312\python.exe" -m pip install -r requirements.txt
```

## Run the Analysis

```powershell
python main.py
```

Or run it with the explicit Python 3.12 interpreter:

```powershell
& "C:\Users\tatta\AppData\Local\Programs\Python\Python312\python.exe" main.py
```

The script creates the required output directories automatically and overwrites
generated files with the latest analysis.

## Input Data

Place both files in `data/` before running the project.

### `historical_data.csv`

Expected fields include:

```text
Account, Coin, Execution Price, Size Tokens, Size USD, Side,
Timestamp IST, Start Position, Direction, Closed PnL,
Transaction Hash, Order ID, Crossed, Fee, Trade ID, Timestamp
```

### `fear_greed_index.csv`

Expected fields:

```text
timestamp, value, classification, date
```

Supported classifications are `Extreme Fear`, `Fear`, `Neutral`, `Greed`, and
`Extreme Greed`. Trades without a matching sentiment date are excluded by the
inner join.

## Generated Outputs

### Reports

| File | Description |
|---|---|
| `outputs/reports/executive_summary.txt` | Dataset overview and headline findings |
| `outputs/reports/automated_insights.txt` | Automatically generated sentiment insights |

### CSV Exports

| File | Description |
|---|---|
| `outputs/exports/sentiment_summary.csv` | PnL, win rate, volume, fees, and counts by sentiment |
| `outputs/exports/risk_summary.csv` | Overall risk-return metrics |
| `outputs/exports/statistical_tests.csv` | Test statistics, p-values, significance, and correlations |
| `outputs/exports/trader_profiles.csv` | Account-level performance and segment labels |
| `outputs/exports/top_traders.csv` | Top 20 traders ranked by total PnL |

### Figures

The pipeline generates 15 PNG charts at 300 DPI:

- Sentiment distribution
- PnL distribution and sentiment boxplot
- Average PnL and win rate by sentiment
- Fear versus Greed performance
- Correlation heatmap
- Trader-tier sentiment heatmap
- Coin sentiment heatmap
- Daily PnL trend
- Drawdown curve
- Risk-return scatter plot
- Top 20 traders
- Whale versus non-whale comparison
- Tail-loss distribution

## Technologies

- `pandas` for data manipulation
- `numpy` for numerical operations
- `scipy` for statistical testing
- `matplotlib` and `seaborn` for visualization

## Limitations

- The analysis is observational and does not establish causality.
- PnL is highly skewed and concentrated among a small number of traders.
- Results depend on the available dates and accounts in the supplied datasets.
- Daily sentiment is joined to each trade and does not represent intraday
  sentiment changes.
- Profit factor, expectancy, and drawdown are descriptive historical metrics,
  not forecasts.
- The drawdown calculation follows the input row order, so chronological input
  ordering is important.

## Disclaimer

This project is intended for educational and analytical purposes only. It is
not financial advice, and the historical results should not be treated as a
guarantee of future performance.
