"""Build the two input cohorts.

Cohort A (domestic, S-1) comes from the Jay Ritter founding-age workbook
already in the project folder. Cohort B (foreign, F-1) comes from EDGAR
discovery (see discovery.py).

Each cohort yields a list of "seed" dicts that feed the row assembler.
"""
from __future__ import annotations

import pandas as pd

from . import config
from .utils import get_logger, cik10

log = get_logger()


def load_cohort_a(domestic_only: bool = True) -> list[dict]:
    """Load Ritter IPOs in the study window.

    ADR (2=ADR) column: 1 = ordinary domestic listing; >1 = ADR/foreign
    structures. domestic_only keeps code 1 (the S-1 domestic cohort).
    """
    df = pd.read_excel(config.RITTER_XLSX, sheet_name=config.RITTER_SHEET)
    df["dt"] = pd.to_datetime(df["offer date"].astype(str), format="%Y%m%d",
                              errors="coerce")
    m = (df["dt"] >= f"{config.START_YEAR}-01-01") & \
        (df["dt"] <= f"{config.END_YEAR}-12-31")
    df = df[m].copy()
    if domestic_only:
        df = df[df["ADR (2=ADR)"] == 1].copy()
    seeds = []
    for _, r in df.iterrows():
        post = str(r["Post-issue shares"]).strip()
        post_shares = float(post) if post not in (".", "", "nan") else None
        tic = r["Ticker"]
        seeds.append({
            "cohort": "A_domestic",
            "expected_form": "S-1",
            "ritter_name": str(r["IPO name"]).strip(),
            "ticker": (str(tic).strip().upper() if pd.notna(tic) else None),
            "cusip": str(r["CUSIP"]).strip() if pd.notna(r["CUSIP"]) else None,
            "offer_date": r["dt"].date(),
            "ritter_post_issue_shares": post_shares,
            "adr_flag": int(r["ADR (2=ADR)"]),
            "cik": None,                      # resolved later via ticker/name
        })
    log.info("Cohort A: %d domestic Ritter IPOs %d-%d",
             len(seeds), config.START_YEAR, config.END_YEAR)
    return seeds


def load_cohort_b(records: list[dict]) -> list[dict]:
    """Turn F-1 discovery records into assembler seeds (CIK already known)."""
    seeds = []
    for r in records:
        d = r["first_f1_date"]
        seeds.append({
            "cohort": "B_foreign",
            "expected_form": "F-1",
            "ritter_name": r["company"],
            "ticker": None,                   # resolved later from submissions
            "cusip": None,
            # The F-1 filing date is NOT the IPO date (often months earlier).
            # Leave offer_date unset so the assembler uses the 424B date.
            "offer_date": None,
            "f1_filing_date": str(d),
            "ritter_post_issue_shares": None,
            "adr_flag": None,
            "cik": cik10(r["cik"]),
            "first_f1_accession": r["first_f1_accession"],
        })
    log.info("Cohort B: %d foreign F-1 issuers", len(seeds))
    return seeds
