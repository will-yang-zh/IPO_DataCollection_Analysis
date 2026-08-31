"""Measurement descriptives for the FinBERT tone upgrade (BERT_UPGRADE_PROMPT.md
Phase 6.5). Read-only; produces the numbers the text-measurement section of the
results memo cites.

Blocks:
  (i)   corpus sentence-label distribution, both scorers
  (ii)  per-document descriptives (mean/sd/p10/p50/p90) of the four bert measures
  (iii) FULL symmetric correlation matrix over the RAW variables
        {bert_neg_share, bert_net_tone, bert_net_tone_prob,
         lm_negative_pct, lm_net_tone, lm_uncertainty_pct}
        on the 1,126-row cik merge of bert_tone.csv and risk_tone.csv.
        bert x bert cells included: if |corr(bert_neg_share, bert_net_tone)| > 0.9
        the two M1 panels are near-redundant, not independent confirmations.
  (iv)  the same matrix for the _z variables on the M1 estimation sample, plus
        the two focal horse-race correlations and VIFs for both horse-race specs
  (v)   cross-scorer r_prosus

Output: reports/bert_measurement.csv (tidy long format) + printed tables.
Usage:  python scripts/bert_measurement.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from patsy import dmatrices
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"
REP = ROOT / "reports"; REP.mkdir(exist_ok=True)
OUT = REP / "bert_measurement.csv"

RAW_VARS = ["bert_neg_share", "bert_net_tone", "bert_net_tone_prob",
            "lm_negative_pct", "lm_net_tone", "lm_uncertainty_pct"]
Z_VARS = [f"{v}_z" for v in RAW_VARS]
BERT_MEASURES = ["bert_neg_share", "bert_pos_share", "bert_net_tone",
                 "bert_net_tone_prob"]

# M1 estimation sample definition, identical to model1.py / robustness.py
DV_RAW = "underpricing_w"
CORE = ["ln_proceeds_z", "firm_age_z", "tech_dummy",
        "sp500_pre15_return_z", "sp500_pre30_vol_z", "ln_rf_words_z"]
HEAD = "lm_uncertainty_pct_z"
BH = "bert_neg_share_z"
LMN = "lm_negative_pct_z"
CL = "home_country"
FE = "ipo_year"

recs: list[dict] = []


def rec(block: str, item: str, stat: str, value) -> None:
    recs.append({"block": block, "item": item, "statistic": stat,
                 "value": None if value is None else float(value)})


def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)


def read_cik(p: Path) -> pd.DataFrame:
    d = pd.read_csv(p, dtype={"cik": str})
    d["cik"] = d["cik"].str.strip().str.zfill(10)
    return d


def corr_block(df: pd.DataFrame, cols: list[str], block: str, title: str) -> pd.DataFrame:
    C = df[cols].corr()
    print(f"\n--- {title} (N={len(df)}) ---")
    print(C.round(3).to_string())
    for a in cols:
        for b in cols:
            rec(block, a, b, C.loc[a, b])
    return C


def vif_block(df: pd.DataFrame, fstr: str, block: str, title: str) -> None:
    _, X = dmatrices(fstr, df, return_type="dataframe")
    keep = [c for c in X.columns if not c.startswith("C(") and c != "Intercept"]
    print(f"\n--- {title} ---")
    print(f"    (VIF computed on the full design matrix incl. year FE; "
          f"non-FE terms shown, N={len(X)})")
    for c in keep:
        v = variance_inflation_factor(X.values, list(X.columns).index(c))
        print(f"    {c:<26} VIF = {v:6.3f}")
        rec(block, c, "vif", v)


def main() -> None:
    bert = read_cik(INTERIM / "bert_tone.csv")
    prosus = read_cik(INTERIM / "bert_tone_prosus.csv")
    lm = read_cik(INTERIM / "risk_tone.csv")

    # ---- (i) corpus sentence-label distribution ------------------------------
    print("=" * 78)
    print("(i) CORPUS SENTENCE-LABEL DISTRIBUTION")
    print("=" * 78)
    rows = []
    for nm, d in (("finbert-tone", bert), ("ProsusAI", prosus)):
        S = int(d.n_sent_scored.sum())
        for k, lab in (("neg", "negative"), ("neu", "neutral"), ("pos", "positive")):
            n = int(d[f"bert_{k}_n"].sum())
            rows.append({"scorer": nm, "label": lab, "n_sentences": n, "share": n / S})
            rec("corpus_label_distribution", f"{nm}:{lab}", "n_sentences", n)
            rec("corpus_label_distribution", f"{nm}:{lab}", "share", n / S)
        rec("corpus_label_distribution", nm, "n_sentences_total", S)
    dist = pd.DataFrame(rows)
    dist["share"] = dist["share"].round(5)
    print(dist.to_string(index=False))
    print(f"\n  documents scored: {len(bert)} | sentences: {int(bert.n_sent_scored.sum()):,}")

    # ---- (ii) per-document descriptives --------------------------------------
    print("\n" + "=" * 78)
    print("(ii) PER-DOCUMENT DESCRIPTIVES, four bert measures (N=%d docs)" % len(bert))
    print("=" * 78)
    rows = []
    for v in BERT_MEASURES + ["bert_neu_share", "n_sent_scored"]:
        s = bert[v].astype(float)
        rows.append({"variable": v, "mean": s.mean(), "sd": s.std(ddof=1),
                     "p10": s.quantile(.10), "p50": s.quantile(.50),
                     "p90": s.quantile(.90), "min": s.min(), "max": s.max()})
        for st in ("mean", "sd", "p10", "p50", "p90", "min", "max"):
            rec("per_doc_descriptives", v, st, rows[-1][st])
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # ---- (iii) raw correlation matrix on the 1,126-row merge ------------------
    print("\n" + "=" * 78)
    print("(iii) RAW CORRELATION MATRIX - 1,126-row cik merge (bert_tone x risk_tone)")
    print("=" * 78)
    m = bert.merge(lm, on="cik", how="inner", validate="one_to_one")
    assert len(m) == 1126, f"expected 1,126 merged rows, got {len(m)}"
    C = corr_block(m, RAW_VARS, "corr_raw_1126", "raw variables")
    r_nn = float(C.loc["bert_neg_share", "bert_net_tone"])
    print(f"\n  corr(bert_neg_share, bert_net_tone) = {r_nn:.4f}")
    if abs(r_nn) > 0.9:
        print("  >> |r| > 0.9: the FinBERT negative and net-tone M1 panels are "
              "NEAR-REDUNDANT.\n     The memo must present them as one measure "
              "viewed two ways, NOT as two\n     independent confirmations.")
    else:
        print("  >> |r| <= 0.9: the two panels carry distinguishable information.")
    rec("redundancy_flag", "bert_neg_share~bert_net_tone", "corr", r_nn)
    rec("redundancy_flag", "bert_neg_share~bert_net_tone", "near_redundant", float(abs(r_nn) > 0.9))

    # ---- (iv) z-scored matrix + VIFs on the estimation sample -----------------
    print("\n" + "=" * 78)
    print("(iv) ESTIMATION SAMPLE: z-scored correlations, focal pairs, horse-race VIFs")
    print("=" * 78)
    d = pd.read_csv(ROOT / "data" / "final" / "analysis_clean.csv", low_memory=False)
    d["up_pct"] = d[DV_RAW] * 100.0
    fa = d["firm_age"].clip(d["firm_age"].quantile(.01), d["firm_age"].quantile(.99))
    d["firm_age_z"] = zscore(fa)
    samp = d.dropna(subset=["up_pct", HEAD, *CORE, CL, FE]).copy()
    print(f"  M1 core sample (dropna on up_pct, {HEAD}, CORE, {CL}, {FE}): N={len(samp)}")
    rec("estimation_sample", "M1_core", "N", len(samp))
    n_missing_bert = int(samp[BH].isna().sum())
    print(f"  rows in that sample missing {BH}: {n_missing_bert}")
    rec("estimation_sample", "M1_core", f"missing_{BH}", n_missing_bert)

    corr_block(samp, Z_VARS, "corr_z_estimation", "z-scored variables, M1 estimation sample")

    r_unc = float(samp[HEAD].corr(samp[BH]))
    r_neg = float(samp[LMN].corr(samp[BH]))
    print(f"\n  FOCAL horse-race correlations (report beside the horse-race rows):")
    print(f"    corr({HEAD}, {BH}) = {r_unc:.4f}   <- Horse race A")
    print(f"    corr({LMN}, {BH}) = {r_neg:.4f}   <- Horse race B")
    rec("horse_race_focal_corr", "A: lm_uncertainty_pct_z~bert_neg_share_z", "corr", r_unc)
    rec("horse_race_focal_corr", "B: lm_negative_pct_z~bert_neg_share_z", "corr", r_neg)

    hra = "up_pct ~ " + " + ".join([HEAD, BH] + CORE + [f"C({FE})"])
    hrb = "up_pct ~ " + " + ".join([LMN, BH] + CORE + [f"C({FE})"])
    hs = samp.dropna(subset=[HEAD, LMN, BH, *CORE])
    vif_block(hs, hra, "vif_horse_race_A", "Horse race A VIFs  (LM uncertainty + FinBERT negative)")
    vif_block(hs, hrb, "vif_horse_race_B", "Horse race B VIFs  (LM negative + FinBERT negative)")

    # ---- (v) cross-scorer ------------------------------------------------------
    print("\n" + "=" * 78)
    print("(v) CROSS-SCORER AGREEMENT (finbert-tone vs ProsusAI)")
    print("=" * 78)
    x = bert.merge(prosus, on="cik", suffixes=("", "_pr"), validate="one_to_one")
    for v in BERT_MEASURES:
        r = float(x[v].corr(x[f"{v}_pr"]))
        print(f"    corr({v:<20}) = {r:.4f}")
        rec("cross_scorer", v, "corr", r)
    r_prosus = float(x.bert_neg_share.corr(x.bert_neg_share_pr))
    branch = ("no regression, footnote" if r_prosus >= 0.8 else
              "one extra M1 row" if r_prosus >= 0.5 else "STOP")
    print(f"\n  r_prosus = {r_prosus:.4f} -> Phase 6.4f branch: {branch}")

    pd.DataFrame(recs).to_csv(OUT, index=False)
    print(f"\nWrote {OUT} ({len(recs)} rows)")


if __name__ == "__main__":
    main()
