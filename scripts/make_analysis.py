"""Build analysis.csv: merge numeric dataset + risk-text features, winsorise, z-score.

Steps:
  1. Load ipo_analysis_usable.csv (the CLEAN sample with a valid underpricing).
  2. Merge Risk-Factors text stats from risk_text/{cik}.md headers (on CIK).
     SHORT-flagged extractions are treated as missing text, not short text.
  3. Derive: ipo_year, foreign dummy, ln_proceeds, ln_market_cap, ln_rf_words.
  4. Winsorise continuous vars at 1%/99% (full-sample quantiles) -> *_w columns.
  5. Z-score the winsorised regressors -> *_z columns (underpricing left raw).
Raw columns are always kept; nothing is overwritten.

Output: ipo_data/output/analysis.csv
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # project root (scripts/..)
SRC = ROOT / "data" / "interim" / "ipo_analysis_usable.csv"
RISK_DIR = ROOT / "risk_text"
OUT = ROOT / "data" / "interim" / "analysis.csv"

WINSOR_P = (0.01, 0.99)

# Not operating-company IPOs; no S-1/F-1 registration exists.
# 0001798618 = PIMCO Dynamic Income Opportunities Fund (closed-end fund, N-2 filer).
EXCLUDE_CIKS = {"0001798618"}

# continuous variables to winsorise (after any log transform)
TONE_VARS = [
    "lm_negative_pct", "lm_positive_pct", "lm_uncertainty_pct",
    "lm_litigious_pct", "lm_strong_modal_pct", "lm_weak_modal_pct",
    "lm_constraining_pct", "lm_net_tone",
]
# FinBERT sentence-share measures (bert_tone.py); winsorised + z-scored with
# the same 1/99 + ddof=0 conventions so coefficients stay pp-per-SD comparable
BERT_VARS = [
    "bert_neg_share", "bert_pos_share", "bert_net_tone", "bert_net_tone_prob",
]
WINSOR_VARS = [
    "underpricing", "price_revision", "overhang_adj",
    "sp500_pre15_return", "sp500_pre30_vol",
    "ln_proceeds", "ln_market_cap", "ln_rf_words",
] + TONE_VARS + BERT_VARS
# of those, the ones that get z-scored (regressors; never the dependent var)
ZSCORE_VARS = [v for v in WINSOR_VARS if v != "underpricing"]


def load_risk_text_stats() -> pd.DataFrame:
    rows = []
    for p in RISK_DIR.glob("*.md"):
        head = p.read_text(encoding="utf-8", errors="replace")[:600]
        wc = re.search(r"word_count: (\d+)", head)
        sf = re.search(r"short_flag: (true|false)", head)
        rows.append({
            "cik": p.stem,
            "rf_word_count": int(wc.group(1)) if wc else np.nan,
            "rf_short_flag": (sf.group(1) == "true") if sf else True,
        })
    df = pd.DataFrame(rows)
    # SHORT extractions are near-certain parse/structure anomalies; treat their
    # length as missing rather than as a genuinely thin disclosure.
    df.loc[df.rf_short_flag, "rf_word_count"] = np.nan
    return df


def winsorise(s: pd.Series, lo: float, hi: float) -> pd.Series:
    ql, qh = s.quantile(lo), s.quantile(hi)
    return s.clip(ql, qh)


def main(src=SRC, out=OUT):
    df = pd.read_csv(src, dtype={"cik": str})
    n0 = len(df)
    df["cik"] = df["cik"].str.strip().str.zfill(10)
    n_excl = df["cik"].isin(EXCLUDE_CIKS).sum()
    if n_excl:
        df = df[~df["cik"].isin(EXCLUDE_CIKS)]
        print(f"excluded {n_excl} non-operating-company row(s) (EXCLUDE_CIKS)")

    # --- dedup cross-cohort duplicates ----------------------------------------
    # ~165 foreign issuers appear in BOTH cohorts (Ritter lists them as domestic
    # AND F-1 discovery finds them). Keep one row per CIK: fewest failures,
    # tie-broken toward B_foreign (the F-1 is the correct form for these filers).
    df["n_failures"] = pd.to_numeric(df["n_failures"], errors="coerce").fillna(99)
    df["_b"] = (df["cohort"] == "B_foreign").astype(int)
    df = (df.sort_values(["n_failures", "_b"], ascending=[True, False])
            .drop_duplicates("cik", keep="first")
            .drop(columns="_b")
            .sort_index())
    print(f"rows: {n0} -> {len(df)} after cross-cohort dedup")

    # --- merge text stats ----------------------------------------------------
    txt = load_risk_text_stats()
    df = df.merge(txt, on="cik", how="left")
    print(f"with risk-text word count: {df.rf_word_count.notna().sum()}")

    # --- merge LM tone (risk_tone.csv from lm_tone.py) ------------------------
    tone_csv = ROOT / "data" / "interim" / "risk_tone.csv"
    if tone_csv.exists():
        tone = pd.read_csv(tone_csv, dtype={"cik": str})
        df = df.merge(tone, on="cik", how="left")
        print(f"with LM tone scores: {df.lm_negative_pct.notna().sum()}")
    else:
        print("risk_tone.csv not found - tone vars skipped")

    # --- merge FinBERT tone (bert_tone.csv from bert_tone.py) -----------------
    bert_csv = ROOT / "data" / "interim" / "bert_tone.csv"
    if bert_csv.exists():
        bert = pd.read_csv(bert_csv, dtype={"cik": str})
        df = df.merge(bert, on="cik", how="left")
        print(f"with FinBERT tone scores: {df.bert_neg_share.notna().sum()}")
    else:
        print("bert_tone.csv not found - bert vars skipped")

    # --- derived vars ---------------------------------------------------------
    df["ipo_year"] = pd.to_datetime(df["ipo_date"], errors="coerce").dt.year
    df["foreign"] = (df["cohort"] == "B_foreign").astype(int)
    df["is_ads_d"] = df["is_ads"].astype(str).str.lower().eq("true").astype(int)
    with np.errstate(invalid="ignore", divide="ignore"):
        df["ln_proceeds"] = np.log(pd.to_numeric(df["gross_proceeds"], errors="coerce"))
        df["ln_market_cap"] = np.log(pd.to_numeric(df["market_cap_offer"], errors="coerce"))
        df["ln_rf_words"] = np.log(df["rf_word_count"])
    df["ln_proceeds"] = df["ln_proceeds"].replace([np.inf, -np.inf], np.nan)
    df["ln_market_cap"] = df["ln_market_cap"].replace([np.inf, -np.inf], np.nan)

    for v in ("underpricing", "price_revision", "overhang",
              "sp500_pre15_return", "sp500_pre30_vol"):
        df[v] = pd.to_numeric(df[v], errors="coerce")

    # --- unit-consistent overhang ----------------------------------------------
    # For ADS issuers shares_offered is in ADSs while shares_outstanding_post is
    # in ordinary shares, inflating overhang by the ADS ratio (OKYO: 2273 -> 34).
    # Adjust where the ratio was parsed; void where it wasn't (units unverifiable);
    # keep the raw value for non-ADS issuers.
    ratio = pd.to_numeric(df["ads_ratio"], errors="coerce")
    off = pd.to_numeric(df["shares_offered"], errors="coerce")
    out_post = pd.to_numeric(df["shares_outstanding_post"], errors="coerce")
    ads = df["is_ads"].astype(str).str.lower().eq("true")
    ord_off = off * ratio
    with np.errstate(invalid="ignore", divide="ignore"):
        adj = (out_post - ord_off) / ord_off
    df["overhang_adj"] = np.where(ads & ratio.notna(), adj,
                                  np.where(ads, np.nan, df["overhang"]))
    print(f"overhang_adj: ratio-corrected {int((ads & ratio.notna()).sum())}, "
          f"voided (ADS, no ratio) {int((ads & ratio.isna()).sum())}, "
          f"raw kept {int((~ads).sum())}")

    # --- winsorise (1%/99%, full sample) -> *_w -------------------------------
    lo, hi = WINSOR_P
    for v in WINSOR_VARS:
        if v not in df.columns:
            continue
        df[f"{v}_w"] = winsorise(df[v], lo, hi)
        nclip = (df[v] != df[f"{v}_w"]).sum() - df[v].isna().sum()
        print(f"  winsorised {v:<20} clipped {nclip:>3} obs "
              f"[{df[v].quantile(lo):.4g}, {df[v].quantile(hi):.4g}]")

    # --- z-score winsorised regressors -> *_z ---------------------------------
    for v in ZSCORE_VARS:
        if f"{v}_w" not in df.columns:
            continue
        s = df[f"{v}_w"]
        df[f"{v}_z"] = (s - s.mean()) / s.std(ddof=0)

    df.to_csv(out, index=False)
    print(f"\nwrote {out} ({len(df)} rows, {len(df.columns)} cols)")
    zcols = [f"{v}_z" for v in ZSCORE_VARS if f"{v}_z" in df.columns]
    print("complete-case count (dep + all z regressors):",
          df[["underpricing_w"] + zcols].dropna().shape[0])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build merged/winsorised/z-scored analysis CSV")
    ap.add_argument("--csv", default=str(SRC), help="input dataset CSV")
    ap.add_argument("--out", default=str(OUT), help="output path")
    a = ap.parse_args()
    main(Path(a.csv), Path(a.out))
