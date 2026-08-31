"""Regenerate ipo_analysis_usable.csv from the full collection (ipo_dataset.csv).

This scoping step had no script (the original 986-row usable file was made ad
hoc). The filter was reverse-engineered from that file and verified to reproduce
it exactly:

    usable = in_scope==True
             & offer_price present
             & first_day_close present
             & underpricing present            (passed the 0.2-5x plausibility guard)
             & is_spac==False & is_unit==False

It keeps every column unchanged (format identical to ipo_dataset.csv), only
dropping rows. This is also where rows we cannot price (no first_day_close, e.g.
delisted/acquired tickers yfinance can't fetch) are dropped BEFORE the expensive
risk-factor scrape + tone scoring, per the agreed workflow. A later CRSP merge
can backfill first_day_close upstream of this step to recover those rows.

Run from project root:  python scripts/make_usable.py
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "interim" / "ipo_dataset.csv"
OUT = ROOT / "data" / "interim" / "ipo_analysis_usable.csv"


def as_bool(s: pd.Series) -> pd.Series:
    """Coerce a string column to boolean (handles 'True'/'False'/'1'/'yes')."""
    return s.str.strip().str.lower().isin(["true", "1", "1.0", "yes"])


def present(s: pd.Series) -> pd.Series:
    """True where a string cell holds a real value (not empty / nan / none)."""
    return ~s.str.strip().str.lower().isin(["", "nan", "none"])


def main():
    # Read EVERY column as text (keep_default_na=False) so formatting is byte-
    # identical to ipo_dataset.csv on output -- crucially cik stays '0001847360',
    # not float '1847360.0' (which broke risk_text filenames + the cik merge).
    df = pd.read_csv(SRC, dtype=str, keep_default_na=False)
    n = len(df)
    in_scope = as_bool(df["in_scope"])
    is_spac = as_bool(df["is_spac"])
    is_unit = as_bool(df["is_unit"])
    has_offer = present(df["offer_price"])
    has_close = present(df["first_day_close"])
    has_up = present(df["underpricing"])

    keep = in_scope & has_offer & has_close & has_up & ~is_spac & ~is_unit
    usable = df[keep].copy()
    usable.to_csv(OUT, index=False)

    # ---- summary -----------------------------------------------------------
    print(f"ipo_dataset.csv rows: {n}")
    print(f"USABLE: {len(usable)}  ->  {OUT.relative_to(ROOT)}")
    print(f"columns preserved: {len(usable.columns)} (same as source: "
          f"{list(usable.columns)==list(df.columns)})")
    print("\nWhy rows are dropped (among in-scope, non-SPAC, non-unit):")
    base_mask = in_scope & ~is_spac & ~is_unit
    b_offer, b_close, b_up = has_offer[base_mask], has_close[base_mask], has_up[base_mask]
    print(f"  in-scope non-SPAC/unit issuers:      {int(base_mask.sum())}")
    print(f"    missing offer_price:               {int((~b_offer).sum())}")
    print(f"    have offer but missing close (DV): {int((b_offer & ~b_close).sum())}")
    print(f"    have close but underpricing nulled (guard): {int((b_close & ~b_up).sum())}")
    print(f"  dropped for SPAC: {int((in_scope & is_spac).sum())} | "
          f"unit: {int((in_scope & is_unit).sum())} | out-of-scope: {int((~in_scope).sum())}")

    usable["yr"] = pd.to_datetime(usable["ipo_date"], errors="coerce").dt.year
    print("\nUsable by cohort:", usable["cohort"].value_counts().to_dict())
    print("Usable by IPO year:")
    print(usable["yr"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
