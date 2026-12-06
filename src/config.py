"""Central configuration for the project.

Every choice that affects results is set here, so the manuscript can cite one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
for _p in (DATA_RAW, DATA_PROC, FIGURES, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

# Sample: start of the second presidential term to the data cut-off
SAMPLE_START = "2025-01-20"
SAMPLE_END = "2026-12-05"          # exclusive
TZ = "America/New_York"

# Posts
POSTS_URL = "https://ix.cnn.io/data/truth-social/truth_archive.csv"
MIN_TEXT_CHARS = 20                # drop posts that are only a link, an image or a video
BURST_MINUTES = 30                 # posts closer than this are merged into one event

# Markets: ETF proxies traded in US regular hours (free, reproducible)
# SPY equities, TLT long Treasuries, UUP US dollar, USO oil, VIXY equity volatility
ASSETS = ["SPY", "TLT", "UUP", "USO", "VIXY"]
PRIMARY_ASSET = "SPY"

# Event windows (minutes)
HORIZONS = [5, 15, 30, 60]
MAIN_HORIZON = 30
LATENCY_MIN = 1                    # we act one minute after the post time
VOL_LOOKBACK_DAYS = 5              # "normal" volatility: 1-min returns of the previous 5 trading days
LARGE_MOVE_Z = 2.0                 # large move = |standardised return| > 2

# Validation
FIRST_TEST_MONTH = "2025-07"       # first walk-forward test month (6 months of training before)
EMBARGO_DAYS = 1                   # gap between training and test sets
RANDOM_STATE = 42

# Backtest
DERISK_EXPOSURE = 0.5              # exposure after an alert (from 100% to 50%)
COST_BPS = 1.0                     # cost per unit of exposure changed, in basis points
ALERT_QUANTILE = 0.80              # alert if predicted probability is above the 80th pct of training predictions

# Text models (both trained before the sample starts: no look-ahead)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # 2021, used in Lab 10.2
TONE_MODEL = "ProsusAI/finbert"                           # 2019, financial sentiment
N_PCA = 10
