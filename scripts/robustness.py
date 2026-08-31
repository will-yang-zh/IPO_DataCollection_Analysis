"""Authoritative inference + robustness for the larger 2014-2025 sample.

WHY THIS EXISTS (read before trusting any p-value from the model scripts):
The estimation sample is ~72% US (one dominant home_country cluster). With one
giant cluster + ~28 small foreign ones, the ANALYTICAL cluster-robust SE is
unreliable and badly OVERSTATES significance (e.g. it reports the headline tone
coefficient at p<0.001 when the wild bootstrap says p~0.10). So this script is
the source of truth for inference:

  * focal coefficient of every model gets a WILD CLUSTER BOOTSTRAP-t p-value
    (Rademacher weights, null imposed, B=1999) alongside the analytical-cluster
    p and the HC1 p, so the gap is visible;
  * a PERIOD SPLIT (2014-2018 vs 2019-2025) exposes survivorship selection:
    older IPOs are only ~33-49% priceable (delisted tickers lose first-day
    prices), so the 2014-2018 cell is a survivor sample;
  * a DV-availability-by-year table quantifies that survivorship directly.

Run from project root:  python scripts/robustness.py
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from patsy import dmatrices
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"; REP.mkdir(exist_ok=True)

DV_RAW = "underpricing_w"
CORE = ["ln_proceeds_z", "firm_age_z", "tech_dummy",
        "sp500_pre15_return_z", "sp500_pre30_vol_z", "ln_rf_words_z"]
EXTRA = ["underwriter_rank_z", "overhang_adj_z"]
TONES = {"Uncertainty": "lm_uncertainty_pct_z", "Negative": "lm_negative_pct_z",
         "Litigious": "lm_litigious_pct_z", "Strong-modal": "lm_strong_modal_pct_z",
         "FinBERT negative":  "bert_neg_share_z",
         "FinBERT net tone":  "bert_net_tone_z",
         # probability-weighted variant: always estimated, always reported
         # (BERT_UPGRADE_PROMPT.md Phase 6.4e). Present in TONES so row()'s
         # dropna machinery covers it, exactly as for every other tone.
         "FinBERT net tone (prob)": "bert_net_tone_prob_z"}
HEAD = "lm_uncertainty_pct_z"
CL = "home_country"; FE = "ipo_year"
B = 1999
SEED = 20260617


def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)


def load():
    d = pd.read_csv(ROOT / "data" / "final" / "analysis_clean.csv", low_memory=False)
    d["up_pct"] = d[DV_RAW] * 100.0
    fa = d["firm_age"].clip(d["firm_age"].quantile(.01), d["firm_age"].quantile(.99))
    d["firm_age_z"] = zscore(fa)
    d["underwriter_rank_z"] = zscore(d["underwriter_rank"])
    return d


def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


def wild_boot(d, fml, term, b=B, seed=SEED):
    """Wild cluster bootstrap-t p for a single coefficient `term` (impose H0=0)."""
    y, X = dmatrices(fml, d, return_type="dataframe")
    cols = list(X.columns)
    if term not in cols:
        return np.nan
    j = cols.index(term)
    X = X.values; y = y.values[:, 0]; n, k = X.shape
    codes, uniq = pd.factorize(d[CL].values); G = len(uniq)
    c = (G / (G - 1)) * ((n - 1) / (n - k))
    Xi = np.linalg.inv(X.T @ X); aj = Xi[j]; h = X @ aj

    def t_of(yv):
        bb = Xi @ (X.T @ yv); r = yv - X @ bb
        v = c * np.sum(np.bincount(codes, weights=h * r, minlength=G) ** 2)
        return bb[j] / np.sqrt(v)

    t0 = t_of(y)
    keep = [i for i in range(k) if i != j]; Xr = X[:, keep]
    br = np.linalg.solve(Xr.T @ Xr, Xr.T @ y); yhat = Xr @ br; rr = y - yhat
    rng = np.random.default_rng(seed)
    hits = sum(abs(t_of(yhat + rng.choice([-1., 1.], size=G)[codes] * rr)) >= abs(t0)
               for _ in range(b))
    return (1 + hits) / (b + 1)


def fml(tone, foreign=False, inter=False, controls=CORE):
    rhs = [tone] + (["foreign"] if foreign else []) + ([f"{tone}:foreign"] if inter else [])
    return "up_pct ~ " + " + ".join(rhs + controls + [f"C({FE})"])


def row(d, model, fstr, term, label):
    s = d.dropna(subset=["up_pct", *[t for t in TONES.values() if t in fstr],
                         *CORE, *( [e for e in EXTRA if e in fstr]), CL, FE])
    # build the actual columns used (parse from formula safely): just dropna on all referenced
    m = smf.ols(fstr, s).fit(cov_type="cluster", cov_kwds={"groups": s[CL]})
    mh = smf.ols(fstr, s).fit(cov_type="HC1")
    bp = wild_boot(s, fstr, term)
    return {"model": model, "term": label, "coef": round(m.params[term], 3),
            "cluster_se": round(m.bse[term], 3), "cluster_p": round(m.pvalues[term], 4),
            "HC1_p": round(mh.pvalues[term], 4), "boot_p": round(bp, 4),
            "boot_sig": stars(bp), "N": int(m.nobs), "clusters": s[CL].nunique()}


def main():
    d = load()
    samp = d.dropna(subset=["up_pct", HEAD, *CORE, CL, FE])
    us = (samp[CL] == "US").mean()
    print(f"Sample N={len(samp)} | US share={us:.0%} (dominant cluster) -> "
          f"analytical cluster SE unreliable; bootstrap is authoritative.\n")

    recs = []
    inter = f"{HEAD}:foreign"
    # M1 (all four tones), M2, M3 focal terms, M4 + its extra controls, foreign-only
    for lab, tv in TONES.items():
        recs.append(row(d, f"M1 [{lab}]", fml(tv), tv, f"tone (b1) [{lab}]"))
    recs.append(row(d, "M2", fml(HEAD, foreign=True), "foreign", "foreign (b2)"))
    recs.append(row(d, "M3", fml(HEAD, True, True), inter, "Tone x Foreign (b3)"))
    recs.append(row(d, "M3", fml(HEAD, True, True), HEAD, "tone (b1)"))
    recs.append(row(d, "M4", fml(HEAD, True, True, CORE + EXTRA), inter, "Tone x Foreign (b3)"))
    recs.append(row(d, "M4", fml(HEAD, True, True, CORE + EXTRA), "overhang_adj_z", "overhang"))
    recs.append(row(d, "M4", fml(HEAD, True, True, CORE + EXTRA), "underwriter_rank_z", "underwriter rank"))
    F = d[d.foreign == 1]
    recs.append(row(F, "Foreign-only", fml(HEAD), HEAD, "tone (b1)"))

    # --- FinBERT additions (BERT_UPGRADE_PROMPT.md Phase 6.4b-6.4d) ----------
    # Everything below goes through row(), so each lands in robustness.csv with
    # all three p-values (cluster / HC1 / wild bootstrap-t, B=1999, SEED). The
    # print-only HEAD period split further down is NOT the pattern to copy.
    BH = "bert_neg_share_z"                       # primary BERT measure
    LMN = "lm_negative_pct_z"                     # dictionary sentiment

    # (b) period split for the primary BERT measure: does the BERT effect also
    #     concentrate in the 2014-2018 survivor cell, as LM uncertainty does?
    recs.append(row(d[d.ipo_year <= 2018], "M1 2014-2018", fml(BH), BH,
                    "tone (b1) [FinBERT negative]"))
    recs.append(row(d[d.ipo_year >= 2019], "M1 2019-2025", fml(BH), BH,
                    "tone (b1) [FinBERT negative]"))

    # (c) Horse race A - incremental information: LM UNCERTAINTY vs upgraded
    #     sentiment. Two constructs, not dictionary-vs-BERT sentiment.
    hra = "up_pct ~ " + " + ".join([HEAD, BH] + CORE + [f"C({FE})"])
    recs.append(row(d, "Horse race A", hra, HEAD, "LM uncertainty"))
    recs.append(row(d, "Horse race A", hra, BH, "FinBERT negative"))

    # (d) Horse race B - the upgrade test: dictionary sentiment vs BERT
    #     sentiment, the direct comparison the "upgrade mattered" claim rests on.
    hrb = "up_pct ~ " + " + ".join([LMN, BH] + CORE + [f"C({FE})"])
    recs.append(row(d, "Horse race B", hrb, LMN, "LM negative"))
    recs.append(row(d, "Horse race B", hrb, BH, "FinBERT negative"))

    # (f) ProsusAI contingency: r_prosus = 0.9312 >= 0.8 at Gate 3.4, so the
    #     pre-registered rule fires branch 1 - NO extra regression, memo
    #     footnote only. Recorded here so the decision is visible in the code.

    tbl = pd.DataFrame(recs)
    print("=== AUTHORITATIVE INFERENCE (boot_p is the trustworthy column) ===")
    print(tbl[["model", "term", "coef", "cluster_p", "HC1_p", "boot_p", "boot_sig", "N"]].to_string(index=False))
    tbl.to_csv(REP / "robustness.csv", index=False)

    # --- period split: survivorship check on H1 (uncertainty) ---------------
    print("\n=== PERIOD SPLIT — H1 (uncertainty): is the effect survivorship-driven? ===")
    for lab, sub in [("Full 2014-2025", d), ("2014-2018 (survivors)", d[d.ipo_year <= 2018]),
                     ("2019-2025", d[d.ipo_year >= 2019])]:
        s = sub.dropna(subset=["up_pct", HEAD, *CORE, CL, FE])
        m = smf.ols(fml(HEAD), s).fit(cov_type="cluster", cov_kwds={"groups": s[CL]})
        bp = wild_boot(s, fml(HEAD), HEAD)
        print(f"  {lab:<24} N={int(m.nobs):4d} b1={m.params[HEAD]:+.2f}  "
              f"cluster_p={m.pvalues[HEAD]:.3f}  boot_p={bp:.3f}{stars(bp)}")

    # --- survivorship magnitude: DV-availability by IPO year ----------------
    print("\n=== SURVIVORSHIP — first-day-price availability by IPO year ===")
    full = pd.read_csv(ROOT / "data" / "interim" / "ipo_dataset.csv", low_memory=False)
    full["yr"] = pd.to_datetime(full["ipo_date"], errors="coerce").dt.year
    g = full[(full.in_scope == True) & (full.is_spac == False) & (full.is_unit == False)
             & full.offer_price.notna()]
    rate = g.groupby("yr").apply(lambda x: x.underpricing.notna().mean())
    surv = pd.DataFrame({"in_scope_priced_rate": rate.round(2),
                         "n_in_scope": g.groupby("yr").size()})
    print(surv.to_string())
    surv.to_csv(REP / "survivorship_by_year.csv")
    print("\nWrote reports/robustness.csv + reports/survivorship_by_year.csv")


if __name__ == "__main__":
    main()
