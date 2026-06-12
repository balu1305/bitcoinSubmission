"""
Project Configuration
"""

from pathlib import Path

# =========================
# Paths
# =========================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

FIGURES_DIR = OUTPUT_DIR / "figures"
REPORTS_DIR = OUTPUT_DIR / "reports"
EXPORTS_DIR = OUTPUT_DIR / "exports"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# Input Files
# =========================

TRADER_DATA_PATH = DATA_DIR / "historical_data.csv"
SENTIMENT_DATA_PATH = DATA_DIR / "fear_greed_index.csv"

# =========================
# Sentiment Mapping
# =========================

SENTIMENT_MAP = {
    "Extreme Fear": 1,
    "Fear": 2,
    "Neutral": 3,
    "Greed": 4,
    "Extreme Greed": 5
}

SENTIMENT_ORDER = [
    "Extreme Fear",
    "Fear",
    "Neutral",
    "Greed",
    "Extreme Greed"
]

# =========================
# Visualization
# =========================

FIG_DPI = 300
FIG_SIZE = (12, 6)

# =========================
# Trader Segmentation
# =========================

TOP_TRADER_PERCENTILE = 0.90
BOTTOM_TRADER_PERCENTILE = 0.10

# =========================
# Statistical Significance
# =========================

SIGNIFICANCE_LEVEL = 0.05