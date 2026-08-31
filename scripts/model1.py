"""Model 1 — pooled baseline (H1).

    UP_i = alpha + beta1 * Tone_i + gamma' X_i + delta_t + eps_i

OLS, DV in percentage points (underpricing_w * 100), year fixed effects via
C(ipo_year), standard errors CLUSTERED by home_country.

Headline Tone = lm_uncertainty_pct_z. The negative / litigious / strong-modal
tone dimensions are run as parallel panels on the SAME core sample so the
coefficients are directly comparable.

Core control set X (decided, full-coverage only):
    ln_proceeds_z, firm_age_z, tech_dummy, sp500_pre15_return_z,
    sp500_pre30_vol_z, ln_rf_words_z

firm_age has no _z in the dataset, so it is built here exactly the way the
pipeline built every other continuous control (make_analysis.py): winsorise at
1%/99% (full-sample quantiles) -> z-score with population std (ddof=0). It is
standardised WITHIN each input file, so firm_age_z in the zero-sample run is on
the 519-row scale, consistent with that file's other _z columns.

Run from project root:  python scripts/model1.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent.parent

# --- model specification ----------------------------------------------------
DV_RAW = "underpricing_w"          # proportion; scaled *100 -> percentage points
CONTROLS = [
    "ln_proceeds_z",
    "firm_age_z",
    "tech_dummy",
    "sp500_pre15_return_z",
    "sp500_pre30_vol_z",
    "ln_rf_words_z",
]
TONES = {
    "Uncertainty (headline)": "lm_uncertainty_pct_z",
    "Negative":               "lm_negative_pct_z",
    "Litigious":              "lm_litigious_pct_z",
    "Strong-modal":           "lm_strong_modal_pct_z",
    "FinBERT negative":  "bert_neg_share_z",
    "FinBERT net tone":  "bert_net_tone_z",
}
CLUSTER = "home_country"
FE = "ipo_year"


def winsorise(s: pd.Series, lo: float = 0.01, hi: float = 0.99) -> pd.Series:
    ql, qh = s.quantile(lo), s.quantile(hi)
    return s.clip(ql, qh)


def zscore(s: pd.Series) -> pd.Series:
    """Match make_analysis.py: population std (ddof=0)."""
    return (s - s.mean()) / s.std(ddof=0)


def build_firm_age_z(df: pd.DataFrame) -> pd.DataFrame:
    """Winsorise(1/99) then z-score firm_age, standardised within this file."""
    df = df.copy()
    fa_w = winsorise(df["firm_age"])
    df["firm_age_z"] = zscore(fa_w)
    return df


def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def fit_one(df: pd.DataFrame, tone: str):
    """Fit Model 1 for a single tone variable on the complete-case sample."""
    cols = ["up_pct", tone, *CONTROLS, CLUSTER, FE]
    d = df.dropna(subset=cols).copy()
    rhs = " + ".join([tone, *CONTROLS, f"C({FE})"])
    model = smf.ols(f"up_pct ~ {rhs}", data=d)
    res = model.fit(cov_type="cluster", cov_kwds={"groups": d[CLUSTER]})
    return res, d


def summarise(res, d, tone, label) -> pd.DataFrame:
    """Tidy one-row-per-term table with cluster-robust inference."""
    ci = res.conf_int(alpha=0.05)
    rows = []
    for term in res.params.index:
        if term.startswith("C("):  # suppress the year-FE dummies in the headline table
            continue
        rows.append({
            "panel": label,
            "tone_var": tone,
            "term": term,
            "coef": res.params[term],
            "cluster_se": res.bse[term],
            "t": res.tvalues[term],
            "p": res.pvalues[term],
            "ci_low": ci.loc[term, 0],
            "ci_high": ci.loc[term, 1],
            "sig": stars(res.pvalues[term]),
        })
    return pd.DataFrame(rows)


def run_file(path: Path, tag: str) -> pd.DataFrame:
    print("\n" + "=" * 78)
    print(f"INPUT: {path.name}   [{tag}]")
    print("=" * 78)
    df = pd.read_csv(path)
    df["up_pct"] = df[DV_RAW] * 100.0
    df = build_firm_age_z(df)

    # Define the core sample on the headline tone so every panel shares it.
    headline = TONES["Uncertainty (headline)"]
    core_cols = ["up_pct", headline, *CONTROLS, CLUSTER, FE]
    core = df.dropna(subset=core_cols).copy()
    print(f"Core sample: {len(core)} rows | "
          f"{(core.foreign == 0).sum()} domestic / {(core.foreign == 1).sum()} foreign | "
          f"{core[CLUSTER].nunique()} country clusters")
    # all four tones share the same missing rows, so the sample is identical
    miss = {lbl: int(core[v].isna().sum()) for lbl, v in TONES.items()}
    assert sum(miss.values()) == 0, f"tone missing inside core sample: {miss}"

    all_tables = []
    for label, tone in TONES.items():
        res, d = fit_one(df, tone)
        assert len(d) == len(core), f"{label}: sample drift {len(d)} vs {len(core)}"
        b, se, p = res.params[tone], res.bse[tone], res.pvalues[tone]
        print(f"\n  [{label:22s}]  {tone}")
        print(f"     beta1 = {b:+.3f} pp  (cluster SE {se:.3f}, "
              f"t={res.tvalues[tone]:+.2f}, p={p:.3f}){stars(p)}   "
              f"N={int(res.nobs)}, clusters={d[CLUSTER].nunique()}, "
              f"adjR2={res.rsquared_adj:.3f}")
        tbl = summarise(res, d, tone, label)
        tbl.insert(0, "input", tag)
        all_tables.append(tbl)

    # Full coefficient table for the headline spec
    print("\n  --- Headline spec, full coefficient table (uncertainty) ---")
    head_res, head_d = fit_one(df, headline)
    print(head_res.summary().tables[1])

    out = pd.concat(all_tables, ignore_index=True)
    return out, core


def main():
    ap = argparse.ArgumentParser(description="Estimate Model 1 (pooled baseline, H1)")
    ap.add_argument("--save", action="store_true",
                    help="write core sample + results table to data/final & reports/")
    args = ap.parse_args()

    print("!! INFERENCE CAVEAT: the cluster-robust p-values below are UNRELIABLE -- "
          "the sample is ~72% US (one dominant home_country cluster), which makes the\n"
          "   analytical clustered SE overstate significance. Use scripts/robustness.py "
          "(wild cluster bootstrap-t) for valid p-values. !!\n")

    main_path = ROOT / "data" / "final" / "analysis_clean.csv"
    # NOTE: the analysis_zero_clean robustness twin is STALE (still the 2019-2025
    # 519-row sample; never regenerated for 2014-2025) -> not run here. The
    # period split (2014-2018 vs 2019-2025) in scripts/robustness.py is the
    # meaningful robustness check and exposes the survivorship selection.
    main_tbl, core = run_file(main_path, "main_2014_2025")

    results = main_tbl

    if args.save:
        rep = ROOT / "reports"
        rep.mkdir(exist_ok=True)
        res_path = rep / "model1_results.csv"
        results.to_csv(res_path, index=False)
        core_path = ROOT / "data" / "final" / "model1_core_sample.csv"
        core.to_csv(core_path, index=False)
        print(f"\nSaved: {res_path}")
        print(f"Saved: {core_path}  ({len(core)} rows)")


if __name__ == "__main__":
    main()
