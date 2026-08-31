"""Model 4 — robustness: add the reserved controls underwriter_rank + overhang.

M4 adds the two controls held out of the core spec because of coverage:
underwriter prestige (Carter-Manaster rank) and share overhang. Both are classic
underpricing determinants but missing ~30-40%, worst on foreign issuers.

Requiring both present collapses the sample from 1,023 to 582 rows, of which only
59 are foreign (US then = 90% of the sample). So M4 is really a robustness
check on the DOMESTIC / pooled relationship; it cannot meaningfully re-test H2
(b3) — the foreign cell is tiny. The b3 column is reported with that caveat.
(These counts are for the 2014-2025 build; the table labels interpolate the
actual N at run time rather than hardcoding it.)

To separate the sample-shrinkage effect from the control effect, three columns:
    M3(core) : core M3 on the full clustered sample          (baseline)
    M3(N4)   : same spec, restricted to the M4 sample        (sample effect)
    M4(N4)   : M3 + underwriter_rank_z + overhang_adj_z       (control effect)

underwriter_rank_z is built here (z-score, ddof=0, NOT winsorised — the rank is
bounded 2-9 and the low-prestige tail is exactly what matters). overhang_adj_z
is the pipeline's existing winsorised+z column. z-scores on full-file scale so
coefficients stay comparable to M1-M3.

Run from project root:  python scripts/model4.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import dmatrices
from statsmodels.stats.outliers_influence import variance_inflation_factor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "figures"; FIGDIR.mkdir(exist_ok=True)
REPDIR = ROOT / "reports"; REPDIR.mkdir(exist_ok=True)

DV_RAW = "underpricing_w"
CORE = ["ln_proceeds_z", "firm_age_z", "tech_dummy",
        "sp500_pre15_return_z", "sp500_pre30_vol_z", "ln_rf_words_z"]
EXTRA = ["underwriter_rank_z", "overhang_adj_z"]
TONES = {"Uncertainty": "lm_uncertainty_pct_z", "Negative": "lm_negative_pct_z",
         "Litigious": "lm_litigious_pct_z", "Strong-modal": "lm_strong_modal_pct_z",
         "FinBERT negative":  "bert_neg_share_z",
         "FinBERT net tone":  "bert_net_tone_z"}
HEADLINE = "lm_uncertainty_pct_z"
CLUSTER = "home_country"; FE = "ipo_year"
B_BOOT = 999; SEED = 12345

LABEL = {HEADLINE: "Uncertain tone (b1)", "foreign": "Foreign (b2)",
         "ln_proceeds_z": "ln(proceeds)", "firm_age_z": "Firm age (z)",
         "tech_dummy": "Tech dummy", "sp500_pre15_return_z": "Mkt return pre-15d",
         "sp500_pre30_vol_z": "Mkt vol pre-30d", "ln_rf_words_z": "ln(RF words)",
         "underwriter_rank_z": "Underwriter rank (z)", "overhang_adj_z": "Overhang (z)"}


def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)


def build(path):
    df = pd.read_csv(path)
    df["up_pct"] = df[DV_RAW] * 100.0
    fa = df["firm_age"].clip(df["firm_age"].quantile(.01), df["firm_age"].quantile(.99))
    df["firm_age_z"] = zscore(fa)
    df["underwriter_rank_z"] = zscore(df["underwriter_rank"])   # bounded rank, no winsor
    return df


def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


def fml(tone, controls, inter=True):
    rhs = [tone, "foreign"] + ([f"{tone}:foreign"] if inter else []) + controls + [f"C({FE})"]
    return "up_pct ~ " + " + ".join(rhs)


def fit(d, tone, controls, inter=True):
    return smf.ols(fml(tone, controls, inter), data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d[CLUSTER]})


def wild_boot_interaction(d, tone, controls, B=B_BOOT, seed=SEED):
    y_df, X_df = dmatrices(fml(tone, controls, True), d, return_type="dataframe")
    cols = list(X_df.columns)
    j = cols.index(next(c for c in cols if ":foreign" in c))
    X = X_df.values; y = y_df.values[:, 0]; n, k = X.shape
    codes, uniq = pd.factorize(d[CLUSTER].values); G = len(uniq)
    c = (G / (G - 1)) * ((n - 1) / (n - k))
    XtX_inv = np.linalg.inv(X.T @ X); aj = XtX_inv[j]; h = X @ aj

    def t_of(yv):
        beta = XtX_inv @ (X.T @ yv); resid = yv - X @ beta
        var_j = c * np.sum(np.bincount(codes, weights=h * resid, minlength=G) ** 2)
        return beta[j] / np.sqrt(var_j)

    t_orig = t_of(y)
    keep = [i for i in range(k) if i != j]; Xr = X[:, keep]
    beta_r = np.linalg.solve(Xr.T @ Xr, Xr.T @ y)
    yhat_r = Xr @ beta_r; resid_r = y - yhat_r
    rng = np.random.default_rng(seed)
    hits = sum(abs(t_of(yhat_r + rng.choice([-1.0, 1.0], size=G)[codes] * resid_r)) >= abs(t_orig)
               for _ in range(B))
    return (1 + hits) / (B + 1)


def cell(res, term):
    if term not in res.params.index:
        return "", ""
    return f"{res.params[term]:.2f}{stars(res.pvalues[term])}", f"({res.bse[term]:.2f})"


def main():
    df = build(ROOT / "data" / "final" / "analysis_clean.csv")
    base = df.dropna(subset=["up_pct", HEADLINE, *CORE, CLUSTER, FE]).copy()      # core M1-M3 sample
    n4 = base.dropna(subset=EXTRA).copy()                                          # M4 sample
    M3_COL = f"M3 ({len(base)})"        # label carries the ACTUAL core-sample N
    inter = f"{HEADLINE}:foreign"

    nf = (n4.foreign == 1).sum(); us = int((n4[CLUSTER] == "US").sum())
    print(f"Base sample: {len(base)}  ->  M4 sample (both extras present): {len(n4)} "
          f"({(n4.foreign==0).sum()} dom / {nf} for)")
    print(f"M4 clusters: {n4[CLUSTER].nunique()} | US = {us} ({us/len(n4):.0%}) | "
          f"foreign clusters: {n4[n4.foreign==1][CLUSTER].nunique()}")

    m3_full = fit(base, HEADLINE, CORE)
    m3_red = fit(n4, HEADLINE, CORE)
    m4 = fit(n4, HEADLINE, CORE + EXTRA)

    # ---- decomposition table ---------------------------------------------
    order = [HEADLINE, "foreign", inter, *CORE, *EXTRA]
    recs = []
    for t in order:
        a, b, c = cell(m3_full, t), cell(m3_red, t), cell(m4, t)
        recs.append({"Variable": LABEL.get(t, t), M3_COL: a[0], "M3 (N4)": b[0], "M4 (N4)": c[0]})
        recs.append({"Variable": "", M3_COL: a[1], "M3 (N4)": b[1], "M4 (N4)": c[1]})
    for name, f in [("N", lambda m: f"{int(m.nobs)}"),
                    ("adj. R2", lambda m: f"{m.rsquared_adj:.3f}")]:
        recs.append({"Variable": name, M3_COL: f(m3_full), "M3 (N4)": f(m3_red), "M4 (N4)": f(m4)})
    for name, vals in [("Controls", ("core", "core", "core+UW+OH")),
                       ("Year FE", ("Yes",) * 3), ("SE", ("cluster",) * 3)]:
        recs.append({"Variable": name, M3_COL: vals[0], "M3 (N4)": vals[1], "M4 (N4)": vals[2]})
    tbl = pd.DataFrame(recs)
    print("\n" + "=" * 78)
    print("M4 ROBUSTNESS TABLE   *** p<.01 ** p<.05 * p<.10")
    print("=" * 78)
    print(tbl.to_string(index=False))
    tbl.to_csv(REPDIR / "results_m4.csv", index=False)

    # ---- b3 in M4 with bootstrap -----------------------------------------
    b3, se3, p3 = m4.params[inter], m4.bse[inter], m4.pvalues[inter]
    pb = wild_boot_interaction(n4, HEADLINE, CORE + EXTRA)
    pb_red = wild_boot_interaction(n4, HEADLINE, CORE)
    print("\n" + "=" * 78); print("b3 (Tone x Foreign) under M4"); print("=" * 78)
    print(f"  {M3_COL} : b3={m3_full.params[inter]:+.2f}  cluster p={m3_full.pvalues[inter]:.3f}")
    print(f"  M3 (N4)  : b3={m3_red.params[inter]:+.2f}  cluster p={m3_red.pvalues[inter]:.3f}  boot p={pb_red:.3f}")
    print(f"  M4 (N4)  : b3={b3:+.2f}  cluster p={p3:.3f}{stars(p3)}  boot p={pb:.3f}{stars(pb)}")

    # ---- by-tone b3 under M4 ---------------------------------------------
    print("\n" + "=" * 78); print("M4 b3 BY TONE  (same N4 sample)"); print("=" * 78)
    print(f"  {'Tone':<13}{'b3 (pp)':>10}{'cluster p':>12}{'boot p':>11}")
    bt = []
    for lab, tv in TONES.items():
        mt = fit(n4, tv, CORE + EXTRA)
        inm = next(c for c in mt.params.index if ":foreign" in c)
        pbt = wild_boot_interaction(n4, tv, CORE + EXTRA)
        bt.append({"tone": lab, "b3": mt.params[inm], "cluster_p": mt.pvalues[inm], "bootstrap_p": pbt})
        print(f"  {lab:<13}{mt.params[inm]:>+10.3f}{mt.pvalues[inm]:>12.3f}{stars(mt.pvalues[inm]):<3}{pbt:>8.3f}{stars(pbt)}")
    pd.DataFrame(bt).to_csv(REPDIR / "results_m4_by_tone.csv", index=False)

    # ---- new controls' own coefficients (the substantive robustness) ------
    print("\n  New controls in M4 (uncertainty spec):")
    for v in EXTRA:
        print(f"    {LABEL[v]:24s} {m4.params[v]:+.3f} pp  (p={m4.pvalues[v]:.3f}{stars(m4.pvalues[v])})")

    # ---- diagnostics ------------------------------------------------------
    warnings.warn(f"M4 sample = {len(n4)} (from {len(base)}): adding UW+overhang drops "
                  f"{len(base)-len(n4)} rows; foreign collapses to {nf} across "
                  f"{n4[n4.foreign==1][CLUSTER].nunique()} clusters. US now {us/len(n4):.0%} -> "
                  f"M4 tests the domestic/pooled spec; b3 is underpowered, treat as descriptive.")
    _, Xv = dmatrices(fml(HEADLINE, CORE + EXTRA, True), n4, return_type="dataframe")
    cv = list(Xv.columns)
    vifs = {v: variance_inflation_factor(Xv.values, cv.index(v))
            for v in [HEADLINE, "foreign", inter, *EXTRA]}
    warnings.warn("VIF: " + "; ".join(f"{LABEL.get(k,k)}={v:.1f}" for k, v in vifs.items()))

    with open(REPDIR / "results_full.txt", "a", encoding="utf-8") as fh:
        fh.write("\n\n" + "=" * 80 + "\nMODEL 4 — full summary (uncertainty, M4 sample)\n")
        fh.write(str(m4.summary()))
        fh.write(f"\n\nb3 M4: cluster p={p3:.4f}, bootstrap p={pb:.4f} (N={len(n4)}, foreign={nf}).\n")

    # ---- fig7: b3 across specs -------------------------------------------
    specs = [(M3_COL, m3_full), ("M3 (N4=%d)" % len(n4), m3_red), ("M4 (N4)", m4)]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (lab, m) in enumerate(specs):
        y = len(specs) - 1 - i
        ci = m.conf_int().loc[inter]; b = m.params[inter]
        hl = lab.startswith("M4")
        ax.errorbar(b, y, xerr=[[b - ci[0]], [ci[1] - b]], fmt="s" if hl else "o",
                    color="black" if hl else "0.45", ms=9 if hl else 6, capsize=4,
                    lw=2.2 if hl else 1.3)
    ax.axvline(0, color="0.3", ls=":", lw=1)
    ax.set_yticks(range(len(specs))); ax.set_yticklabels([s[0] for s in specs][::-1])
    ax.set_xlabel("b3 Tone x Foreign (pp/SD), 95% clustered CI")
    ax.set_title("H2 interaction across specifications (M4 adds UW rank + overhang)")
    fig.tight_layout(); fig.savefig(FIGDIR / "fig7_m4_b3.png"); plt.close(fig)

    print("\nWrote: reports/results_m4.csv, results_m4_by_tone.csv, results_full.txt(appended)")
    print("Wrote: figures/fig7_m4_b3.png")


if __name__ == "__main__":
    main()
