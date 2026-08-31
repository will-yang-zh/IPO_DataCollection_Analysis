"""Central configuration for the IPO data-collection pipeline.

Edit CONTACT_EMAIL if you want SEC's User-Agent to point at a different
address. SEC requires a descriptive UA with a contact; requests without it
get throttled/blocked.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- Identity / SEC fair-access policy -------------------------------------
CONTACT_EMAIL = "will.yang.zh@gmail.com"
USER_AGENT = f"Dissertation IPO Research ({CONTACT_EMAIL})"

# SEC asks for <= 10 requests/sec. We pace slightly under that.
MAX_REQUESTS_PER_SEC = 8.0
MIN_REQUEST_INTERVAL = 1.0 / MAX_REQUESTS_PER_SEC  # seconds between requests

# --- Study window ----------------------------------------------------------
START_YEAR = 2014
END_YEAR = 2025
# Discovery scans F-1 filings from one year before the window, because an F-1
# filed late in year Y often prices (the 424B / IPO) early in year Y+1.
DISCOVERY_LOOKBACK_YEARS = 1
US_EXCHANGES = {"NYSE", "Nasdaq", "NASDAQ", "NYSE American", "NYSEArca", "NYSE Arca", "Cboe"}

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent          # ...\Dissertation
PKG = Path(__file__).resolve().parent                  # ...\Dissertation\ipo_pipeline
# DATA_DIR holds the pipeline's working cache + logs (heavy, kept in place).
DATA_DIR = Path(os.environ.get("IPO_DATA_DIR", str(ROOT / "ipo_data")))
CACHE_DIR = DATA_DIR / "cache"                          # raw filing HTML / json / idx
HTTP_CACHE = CACHE_DIR / "http"
INDEX_CACHE = CACHE_DIR / "form_index"
# Datasets now live under data/interim (stage-based layout), not ipo_data/output.
OUTPUT_DIR = ROOT / "data" / "interim"
LOG_DIR = DATA_DIR / "logs"

# Cohort A input (Jay Ritter founding-age file)
RITTER_XLSX = ROOT / "inputs" / "IPO-age.xlsx"
RITTER_SHEET = "1975-2025"

# Output files
COHORT_B_DISCOVERY_CSV = OUTPUT_DIR / "cohort_b_f1_discovery.csv"
OUTPUT_CSV = OUTPUT_DIR / "ipo_dataset.csv"
SAMPLE_CSV = OUTPUT_DIR / "ipo_dataset_sample.csv"

# yfinance: how many trading days around the IPO to look for the first close
FIRST_DAY_WINDOW = 7      # search window (calendar days) for first traded close
SP500_TICKER = "^GSPC"
PRE_IPO_RETURN_DAYS = 15  # trading days for pre-IPO S&P return
PRE_IPO_VOL_DAYS = 30     # trading days for pre-IPO S&P realised volatility

for _d in (DATA_DIR, CACHE_DIR, HTTP_CACHE, INDEX_CACHE, OUTPUT_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)
