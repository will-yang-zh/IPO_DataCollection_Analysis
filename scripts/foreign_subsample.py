"""Foreign-only subsample for H2.

The pooled M3 interaction (b3) is underpowered: one US cluster holds 67% of the
rows. This script throws the domestic issuers out and asks the H2 question
directly WITHIN the foreign cohort:

    UP_i = a + b1*Tone_i + g'X_i + d_t + e_i        (foreign issuers only)

b1 here is the foreign tone slope that M3 estimated as b1+b3 (= +2.87 pp/SD for
uncertainty), now estimated on its own — no dominant US cluster, controls and
year FE fit within-foreign. SEs clustered by home_country (27 foreign clusters,
8 of them singletons + Hong Kong 33%), so b1 also gets a wild-cluster
bootstrap-t p (Rademacher, H0 imposed, B=999).

Domestic-only is reported alongside for contrast, but with HC1 SEs — domestic
issuers are all home_country="US" (a single cluster), so clustering is
degenerate there.

z-scores are kept on the FULL-FILE scale (not re-standardised within foreign) so
b1 stays directly comparable to M1/M3. firm_age_z is rebuilt the same way as in
models_23.py.

Run from project root:  python scripts/foreign_subsample.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import dmatrices

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "figures"; FIGDIR.mkdir(exist_ok=True)
REPDIR = ROOT / "reports"; REPDIR.mkdir(exist_ok=True)

DV_RAW = "underpricing_w"
CONTROLS = ["ln_proceeds_z", "firm_age_z", "tech_dummy",
            "sp500_pre15_return_z", "sp500_pre30_vol_z", "ln_rf_words_z"]
TONES = {"Uncertainty": "lm_uncertainty_pct_z", "Negative": "lm_negative_pct_z",
         "Litigious": "lm_litigious_pct_z", "Strong-modal": "lm_strong_modal_pct_z",
         "FinBERT negative":  "bert_neg_share_z",
         "FinBERT net tone":  "bert_net_tone_z"}
HEADLINE = "lm_uncertainty_pct_z"
CLUSTER = "home_country"
FE = "ipo_year"
B_BOOT = 999
SEED = 12345


def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)


def build_sample(path):
    df = pd.read_csv(path)
    df["up_pct"] = df[DV_RAW] * 100.0
    fa = df["firm_age"].clip(df["firm_age"].quantile(.01), df["firm_age"].quantile(.99))
    df["firm_age_z"] = zscore(fa)
    samp = df.dropna(subset=["up_pct", HEADLINE, *CONTROLS, CLUSTER, FE]).copy()
    return samp


def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


def fml(tone):
    return "up_pct ~ " + " + ".join([tone, *CONTROLS, f"C({FE})"])


def wild_cluster_boot(d, tone, B=B_BOOT, seed=SEED):
    """WCR bootstrap-t p for the tone coefficient (impose H0: b1=0)."""
    y_df, X_df = dmatrices(fml(tone), d, return_type="dataframe")
    cols = list(X_df.columns)
    j = cols.index(tone)
    X = X_df.values; y = y_df.values[:, 0]
    n, k = X.shape
    codes, uniq = pd.factorize(d[CLUSTER].values)
    G = len(uniq)
    c = (G / (G - 1)) * ((n - 1) / (n - k))
    XtX_inv = np.linalg.inv(X.T @ X)
    aj = XtX_inv[j]; h = X @ aj

    def t_of(yv):
        beta = XtX_inv @ (X.T @ yv)
        resid = yv - X @ beta
        m = h * resid
        var_j = c * np.sum(np.bincount(codes, weights=m, minlength=G) ** 2)
        return beta[j] / np.sqrt(var_j)

    t_orig = t_of(y)
    keep = [i for i in range(k) if i != j]
    Xr = X[:, keep]
    beta_r = np.linalg.solve(Xr.T @ Xr, Xr.T @ y)
    resid_r = y - Xr @ beta_r
    yhat_r = Xr @ beta_r
    rng = np.random.default_rng(seed)
    hits = sum(abs(t_of(yhat_r + rng.choice([-1.0, 1.0], size=G)[codes] * resid_r))
               >= abs(t_orig) for _ in range(B))
    return (1 + hits) / (B + 1)


def fit_foreign(d, tone):
    return smf.ols(fml(tone), data=d).fit(cov_type="cluster", cov_kwds={"groups": d[CLUSTER]})


def main():
    samp = build_sample(ROOT / "data" / "final" / "analysis_clean.csv")
    F = samp[samp.foreign == 1].copy()
    D = samp[samp.foreign == 0].copy()
    nF, gF = len(F), F[CLUSTER].nunique()
    print(f"Foreign-only sample: N={nF}, clusters={gF} "
          f"(largest {F[CLUSTER].value_counts().iloc[0]}={F[CLUSTER].value_counts().iloc[0]/nF:.0%}, "
          f"{int((F[CLUSTER].value_counts()==1).sum())} singletons)")

    # ---- foreign-only, all four tones -------------------------------------
    print("\n" + "=" * 76)
    print("FOREIGN-ONLY  b1 (tone slope)   *** p<.01 ** p<.05 * p<.10")
    print("=" * 76)
    print(f"  {'Tone':<13}{'b1 (pp/SD)':>12}{'cluster SE':>12}{'cluster p':>12}{'boot p':>11}")
    rows = []
    for lab, tv in TONES.items():
        m = fit_foreign(F, tv)
        b, se, p = m.params[tv], m.bse[tv], m.pvalues[tv]
        pb = wild_cluster_boot(F, tv)
        rows.append({"tone": lab, "tone_var": tv, "b1": b, "cluster_se": se,
                     "cluster_p": p, "bootstrap_p": pb, "N": int(m.nobs),
                     "clusters": gF, "adj_r2": m.rsquared_adj})
        print(f"  {lab:<13}{b:>+12.3f}{se:>12.3f}{p:>11.3f}{stars(p):<3}{pb:>9.3f}{stars(pb)}")
    pd.DataFrame(rows).to_csv(REPDIR / "results_foreign_subsample.csv", index=False)

    # ---- headline: foreign vs domivnstic vs pooled ------------------------
    mF = fit_foreign(F, HEADLINE)
    mD = smf.ols(fml(HEADLINE), data=D).fit(cov_type="HC1")          # 1 cluster -> HC1
    mP = smf.ols(fml(HEADLINE), data=samp).fit(cov_type="HC1")        # pooled M1 (HC1)
    bF, pF = mF.params[HEADLINE], mF.pvalues[HEADLINE]
    pbF = wild_cluster_boot(F, HEADLINE)

    print("\n" + "=" * 76)
    print("HEADLINE (uncertain tone) — slope by where it is estimated")
    print("=" * 76)
    print(f"  Foreign-only   b1 = {bF:+.3f} pp/SD  (cluster SE {mF.bse[HEADLINE]:.3f}, "
          f"cluster p={pF:.3f}{stars(pF)}, bootstrap p={pbF:.3f}{stars(pbF)})  N={int(mF.nobs)}")
    print(f"  Domestic-only  b1 = {mD.params[HEADLINE]:+.3f} pp/SD  (HC1 SE "
          f"{mD.bse[HEADLINE]:.3f}, p={mD.pvalues[HEADLINE]:.3f}{stars(mD.pvalues[HEADLINE])})  "
          f"N={int(mD.nobs)}  [single US cluster -> HC1]")
    print(f"  Pooled M1      b1 = {mP.params[HEADLINE]:+.3f} pp/SD  (HC1 SE "
          f"{mP.bse[HEADLINE]:.3f}, p={mP.pvalues[HEADLINE]:.3f}{stars(mP.pvalues[HEADLINE])})  "
          f"N={int(mP.nobs)}")
    print(f"\n  PLAIN ENGLISH: within foreign issuers, a one-SD rise in uncertain tone "
          f"predicts {bF:+.2f}pp underpricing (cluster p={pF:.3f}, bootstrap p={pbF:.3f}) "
          f"-- {'significant' if pbF < .10 else 'NOT significant'} once the dominant US "
          f"cluster is removed.")

    # ---- full summary of the foreign-only headline model ------------------
    print("\n" + "#" * 76)
    print("FOREIGN-ONLY full summary (uncertain tone)")
    print("#" * 76)
    print(mF.summary())

    # NOTE: the analysis_zero_clean robustness twin is STALE (2019-2025, never
    # regenerated for 2014-2025) -> dropped. See scripts/robustness.py for the
    # period split, which is the meaningful robustness check here.

    # ---- diagnostics ------------------------------------------------------
    warnings.warn(f"Foreign-only: {nF} obs, {gF} clusters, {int((F[CLUSTER].value_counts()==1).sum())} "
                  f"singletons; z-scores kept on full-file scale (b1 comparable to M1/M3).")
    warnings.warn("Domestic-only uses HC1 (all home_country='US' = a single cluster, "
                  "clustering degenerate). Pooled M1 also HC1.")

    # ---- fig6: slope comparison ------------------------------------------
    specs = [("Foreign-only\n(cluster)", mF, "black", "s"),
             ("Domestic-only\n(HC1)", mD, "0.45", "o"),
             ("Pooled M1\n(HC1)", mP, "0.45", "o")]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (lab, m, col, mk) in enumerate(specs):
        y = len(specs) - 1 - i
        ci = m.conf_int().loc[HEADLINE]
        b = m.params[HEADLINE]
        hl = i == 0
        ax.errorbar(b, y, xerr=[[b - ci[0]], [ci[1] - b]], fmt=mk, color=col,
                    ms=9 if hl else 6, capsize=4, lw=2.2 if hl else 1.3, zorder=3 if hl else 2)
    ax.axvline(0, color="0.3", ls=":", lw=1)
    ax.set_yticks(range(len(specs))); ax.set_yticklabels([s[0] for s in specs][::-1])
    ax.set_xlabel("Uncertain-tone slope b1 (pp per SD), 95% CI")
    ax.set_title("Tone-underpricing slope: foreign-only vs domestic vs pooled")
    fig.tight_layout(); fig.savefig(FIGDIR / "fig6_foreign_slope.png"); plt.close(fig)

    print("\nWrote: reports/results_foreign_subsample.csv ; figures/fig6_foreign_slope.png")


if __name__ == "__main__":
    main()
