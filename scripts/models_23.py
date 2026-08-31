"""Models 2 & 3 — foreign level effect (M2) and the tone x foreign interaction
(M3, the H2 core result), with Model 1 re-run for one comparable table.

    M1: UP = a + b1*Tone + g'X + d_t + e                       (HC1 robust SE)
    M2: UP = a + b1*Tone + b2*Foreign + g'X + d_t + e          (cluster by country)
    M3: UP = a + b1*Tone + b2*Foreign + b3*(Tone x Foreign)    (cluster by country)
            + g'X + d_t + e

DV = underpricing_w * 100 (percentage points). Year FE via C(ipo_year).
Core controls (carried from M1, z-scored set): ln_proceeds_z, firm_age_z,
tech_dummy, sp500_pre15_return_z, sp500_pre30_vol_z, ln_rf_words_z.
underwriter_rank / overhang_adj stay excluded (reserved for M4).

b3 = how much steeper the tone->underpricing slope is for foreign vs domestic.
Tone effect = b1 (domestic), b1+b3 (foreign).

SEs clustered by home_country (domestic all share "US"). Rows with missing
home_country are dropped from the clustered models. Because clusters are
imbalanced (one big US cluster + ~27 small foreign), b3 also gets a WILD CLUSTER
BOOTSTRAP-t p-value (Rademacher weights, null imposed, B=999) alongside the
analytical-cluster p.

Run from project root:  python scripts/models_23.py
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
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "figures"; FIGDIR.mkdir(exist_ok=True)
REPDIR = ROOT / "reports"; REPDIR.mkdir(exist_ok=True)

# --- specification ----------------------------------------------------------
DV_RAW = "underpricing_w"
CONTROLS = [
    "ln_proceeds_z", "firm_age_z", "tech_dummy",
    "sp500_pre15_return_z", "sp500_pre30_vol_z", "ln_rf_words_z",
]
TONES = {                                   # label -> z-scored variable
    "Uncertainty": "lm_uncertainty_pct_z",
    "Negative":    "lm_negative_pct_z",
    "Litigious":   "lm_litigious_pct_z",
    "Strong-modal": "lm_strong_modal_pct_z",
    "FinBERT negative":  "bert_neg_share_z",
    "FinBERT net tone":  "bert_net_tone_z",
}
TONE_PCT = {                                # label -> raw % share (for fig5)
    "Uncertainty": "lm_uncertainty_pct",
    "Negative":    "lm_negative_pct",
    "Litigious":   "lm_litigious_pct",
    "Strong-modal": "lm_strong_modal_pct",
}
HEADLINE = "lm_uncertainty_pct_z"
CLUSTER = "home_country"
FE = "ipo_year"
B_BOOT = 999
SEED = 12345

CTRL_LABEL = {
    "ln_proceeds_z": "ln(proceeds)", "firm_age_z": "Firm age (z)",
    "tech_dummy": "Tech dummy", "sp500_pre15_return_z": "Mkt return pre-15d",
    "sp500_pre30_vol_z": "Mkt vol pre-30d", "ln_rf_words_z": "ln(RF words)",
}


# --- helpers ----------------------------------------------------------------
def zscore(s):                       # match make_analysis.py (population std)
    return (s - s.mean()) / s.std(ddof=0)


def build_sample(path: Path):
    df = pd.read_csv(path)
    df["up_pct"] = df[DV_RAW] * 100.0
    fa = df["firm_age"].clip(df["firm_age"].quantile(.01), df["firm_age"].quantile(.99))
    df["firm_age_z"] = zscore(fa)
    base = df.dropna(subset=["up_pct", HEADLINE, *CONTROLS])
    samp = base.dropna(subset=[CLUSTER, FE]).copy()
    return df, base, samp


def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


def fml(tone, with_foreign=False, with_inter=False):
    rhs = [tone]
    if with_foreign:
        rhs.append("foreign")
    if with_inter:
        rhs.append(f"{tone}:foreign")
    rhs += CONTROLS + [f"C({FE})"]
    return f"up_pct ~ " + " + ".join(rhs)


def fit(samp, tone, with_foreign=False, with_inter=False, cluster=True):
    res = smf.ols(fml(tone, with_foreign, with_inter), data=samp)
    if cluster:
        return res.fit(cov_type="cluster", cov_kwds={"groups": samp[CLUSTER]})
    return res.fit(cov_type="HC1")


# --- wild cluster bootstrap-t for b3 (restricted, Rademacher) ---------------
def wild_cluster_boot(samp, tone, B=B_BOOT, seed=SEED):
    """WCR bootstrap-t p-value for the interaction coef (impose H0: b3=0).

    Cameron-Gelbach-Miller / Roodman: residuals from the RESTRICTED model
    (M2, no interaction) are reflected by a cluster-level Rademacher sign and
    the FULL model (M3) refit each rep; compare bootstrap |t| to original |t|.
    The cluster-SE small-sample constant cancels in the ratio, so the p-value
    is robust to its exact value.
    """
    y_full, X_full = dmatrices(fml(tone, True, True), samp, return_type="dataframe")
    cols = list(X_full.columns)
    jname = next(c for c in cols if c.startswith(f"{tone}:") or c.endswith(":foreign") and tone in c)
    j = cols.index(jname)
    X = X_full.values
    y = y_full.values[:, 0]
    n, k = X.shape
    codes, uniq = pd.factorize(samp[CLUSTER].values)
    G = len(uniq)
    c = (G / (G - 1)) * ((n - 1) / (n - k))      # cancels, kept for transparency

    XtX_inv = np.linalg.inv(X.T @ X)
    aj = XtX_inv[j]
    h = X @ aj                                   # so that b_j = h . y

    def t_of(yv):
        beta = XtX_inv @ (X.T @ yv)
        resid = yv - X @ beta
        m = h * resid
        var_j = c * np.sum(np.bincount(codes, weights=m, minlength=G) ** 2)
        return beta[j] / np.sqrt(var_j)

    t_orig = t_of(y)

    # restricted (drop interaction column) -> fitted + residuals under H0
    keep = [i for i in range(k) if i != j]
    Xr = X[:, keep]
    beta_r = np.linalg.solve(Xr.T @ Xr, Xr.T @ y)
    yhat_r = Xr @ beta_r
    resid_r = y - yhat_r

    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(B):
        w = rng.choice([-1.0, 1.0], size=G)[codes]
        ystar = yhat_r + w * resid_r
        if abs(t_of(ystar)) >= abs(t_orig):
            hits += 1
    p_boot = (1 + hits) / (B + 1)
    return t_orig, p_boot, jname


# --- results table (M1 | M2 | M3) -------------------------------------------
def fmt_cell(res, term):
    if term not in res.params.index:
        return "", ""
    return f"{res.params[term]:.2f}{stars(res.pvalues[term])}", f"({res.bse[term]:.2f})"


def build_table(m1, m2, m3, tone, inter_name):
    rows = [
        (tone, "Uncertain tone (b1)"),
        ("foreign", "Foreign (b2)"),
        (inter_name, "Tone x Foreign (b3)"),
        *[(c, CTRL_LABEL[c]) for c in CONTROLS],
    ]
    recs = []
    for term, label in rows:
        c1 = fmt_cell(m1, term); c2 = fmt_cell(m2, term); c3 = fmt_cell(m3, term)
        recs.append({"Variable": label, "M1": c1[0], "M2": c2[0], "M3": c3[0]})
        recs.append({"Variable": "", "M1": c1[1], "M2": c2[1], "M3": c3[1]})
    foot = [
        ("N", *(f"{int(m.nobs)}" for m in (m1, m2, m3))),
        ("adj. R2", *(f"{m.rsquared_adj:.3f}" for m in (m1, m2, m3))),
        ("Controls", "Yes", "Yes", "Yes"),
        ("Year FE", "Yes", "Yes", "Yes"),
        ("SE", "HC1 robust", "cluster(country)", "cluster(country)"),
    ]
    for label, a, b, c in foot:
        recs.append({"Variable": label, "M1": a, "M2": b, "M3": c})
    tbl = pd.DataFrame(recs)
    return tbl


# ============================ FIGURES =======================================
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .25,
                     "savefig.dpi": 300, "figure.dpi": 110})


def fig1_two_slope(samp):
    fig, ax = plt.subplots(figsize=(7, 5))
    grp = {0: ("Domestic", "o", "0.55", "none"), 1: ("Foreign", "^", "black", "black")}
    slopes = {}
    for f, (lab, mk, col, fc) in grp.items():
        d = samp[samp.foreign == f]
        ax.scatter(d[HEADLINE], d["up_pct"], marker=mk, s=22, alpha=.45,
                   edgecolors=col, facecolors=fc if fc != "none" else "none",
                   linewidths=.7, label=f"{lab} (n={len(d)})")
        b, a = np.polyfit(d[HEADLINE], d["up_pct"], 1)
        slopes[lab] = b
        xs = np.linspace(d[HEADLINE].quantile(.01), d[HEADLINE].quantile(.99), 50)
        ls = "--" if f == 0 else "-"
        ax.plot(xs, a + b * xs, ls, color=col if col != "0.55" else "0.35", lw=2.2)
    ax.text(.03, .97, f"Domestic slope: {slopes['Domestic']:+.2f} pp / SD\n"
                      f"Foreign slope:  {slopes['Foreign']:+.2f} pp / SD",
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.6"))
    ax.set_ylim(-60, 230)
    ax.set_xlabel("Uncertain tone (z-score of L&M uncertainty word share)")
    ax.set_ylabel("Underpricing (percentage points)")
    ax.set_title("Underpricing vs uncertain tone, by issuer cohort")
    ax.legend(loc="upper right", framealpha=.9)
    fig.tight_layout(); fig.savefig(FIGDIR / "fig1_two_slope_scatter.png"); plt.close(fig)


def fig2_coef(m3, tone, inter_name):
    terms = [inter_name, "foreign", tone, *CONTROLS]
    labels = ["Tone x Foreign (b3)", "Foreign (b2)", "Uncertain tone (b1)",
              *[CTRL_LABEL[c] for c in CONTROLS]]
    ci = m3.conf_int()
    coefs = [m3.params[t] for t in terms]
    lo = [ci.loc[t, 0] for t in terms]; hi = [ci.loc[t, 1] for t in terms]
    y = np.arange(len(terms))[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (yy, cf, l, h) in enumerate(zip(y, coefs, lo, hi)):
        hl = (terms[i] == inter_name)
        ax.errorbar(cf, yy, xerr=[[cf - l], [h - cf]], fmt="s" if hl else "o",
                    color="black" if hl else "0.45", ms=8 if hl else 5,
                    capsize=3, lw=2 if hl else 1.2, zorder=3 if hl else 2)
    ax.axvline(0, color="0.3", lw=1, ls=":")
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlabel("Coefficient (pp), 95% clustered-SE CI")
    ax.set_title("Model 3 coefficients (b3 highlighted)")
    fig.tight_layout(); fig.savefig(FIGDIR / "fig2_coefficient_plot.png"); plt.close(fig)


def fig3_density(samp):
    fig, ax = plt.subplots(figsize=(7, 5))
    xs = np.linspace(-60, 160, 400)
    sty = {0: ("Domestic", "-", "0.45"), 1: ("Foreign", "--", "black")}
    for f, (lab, ls, col) in sty.items():
        d = samp[samp.foreign == f]["up_pct"]
        kde = gaussian_kde(d)
        ax.plot(xs, kde(xs), ls, color=col, lw=2, label=f"{lab} (mean {d.mean():.1f} pp)")
        ax.axvline(d.mean(), color=col, ls=ls, lw=1, alpha=.6)
    ax.set_xlabel("Underpricing (percentage points)")
    ax.set_ylabel("Kernel density")
    ax.set_title("Underpricing distribution by cohort")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_underpricing_by_cohort.png"); plt.close(fig)


def fig4_predicted(m3, samp, tone):
    grid = np.linspace(samp[tone].quantile(.02), samp[tone].quantile(.98), 60)
    means = {c: samp[c].mean() for c in CONTROLS}
    yr = int(samp[FE].mode().iloc[0])
    sty = {0: ("Domestic", "-", "0.45"), 1: ("Foreign", "--", "black")}
    fig, ax = plt.subplots(figsize=(7, 5))
    for f, (lab, ls, col) in sty.items():
        nd = pd.DataFrame({tone: grid, "foreign": f, FE: yr, **means})
        pr = m3.get_prediction(nd).summary_frame(alpha=0.05)
        ax.plot(grid, pr["mean"], ls, color=col, lw=2, label=lab)
        ax.fill_between(grid, pr["mean_ci_lower"], pr["mean_ci_upper"],
                        color=col, alpha=.15)
    ax.set_xlabel("Uncertain tone (z-score)")
    ax.set_ylabel("Predicted underpricing (pp)")
    ax.set_title(f"Predicted underpricing vs uncertain tone (controls at means, {yr})")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIGDIR / "fig4_predicted_underpricing.png"); plt.close(fig)


def fig5_tone_by_cohort(samp):
    labels = list(TONE_PCT.keys())
    x = np.arange(len(labels)); w = .38
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for f, (lab, col, hatch) in {0: ("Domestic", "0.7", ""),
                                 1: ("Foreign", "0.3", "//")}.items():
        d = samp[samp.foreign == f]
        means = [d[TONE_PCT[t]].mean() for t in labels]
        cis = [1.96 * d[TONE_PCT[t]].std(ddof=1) / np.sqrt(d[TONE_PCT[t]].notna().sum())
               for t in labels]
        ax.bar(x + (w / 2 if f else -w / 2), means, w, yerr=cis, capsize=3,
               color=col, edgecolor="black", hatch=hatch, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean word share (% of L&M-classified words)")
    ax.set_title("L&M tone composition by cohort (95% CI)")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIGDIR / "fig5_tone_by_cohort.png"); plt.close(fig)


# ============================ MAIN ==========================================
def main():
    df, base, samp = build_sample(ROOT / "data" / "final" / "analysis_clean.csv")
    n_clusters = samp[CLUSTER].nunique()
    us_size = int((samp[CLUSTER] == "US").sum())

    # ---- fit the three headline models on the common clustered sample ------
    m1 = fit(samp, HEADLINE, cluster=False)                       # HC1
    m2 = fit(samp, HEADLINE, with_foreign=True)                   # cluster
    m3 = fit(samp, HEADLINE, with_foreign=True, with_inter=True)  # cluster
    inter_name = next(c for c in m3.params.index if ":foreign" in c)

    # ---- b3: analytical + wild cluster bootstrap ---------------------------
    t_orig, p_boot, _ = wild_cluster_boot(samp, HEADLINE)
    b3 = m3.params[inter_name]; se3 = m3.bse[inter_name]; p3 = m3.pvalues[inter_name]
    b1 = m3.params[HEADLINE]

    print("\n" + "#" * 78)
    print("MODEL 3 — full summary (headline tone = uncertainty)")
    print("#" * 78)
    print(m3.summary())

    print("\n" + "=" * 78)
    print("b3  (Tone x Foreign) — THE H2 RESULT")
    print("=" * 78)
    print(f"  b3          = {b3:+.3f} pp per SD")
    print(f"  cluster SE  = {se3:.3f}   (analytical, clustered by country)")
    print(f"  cluster t/p = {m3.tvalues[inter_name]:+.2f} / {p3:.4f}{stars(p3)}")
    print(f"  wild-cluster bootstrap-t p = {p_boot:.4f}{stars(p_boot)}  "
          f"(Rademacher, H0 imposed, B={B_BOOT})")
    print(f"  tone slope: domestic b1 = {b1:+.2f} pp/SD ; "
          f"foreign b1+b3 = {b1 + b3:+.2f} pp/SD")
    direction = "more" if b3 > 0 else "less"
    print(f"\n  PLAIN ENGLISH: b3 = {b3:+.2f}pp (cluster p={p3:.3f}, bootstrap "
          f"p={p_boot:.3f}): a one-SD rise in uncertain tone predicts {abs(b3):.2f}pp "
          f"{direction} underpricing for FOREIGN issuers over and above the domestic "
          f"relationship — {'consistent with' if b3 > 0 else 'against'} amplification (H2).")

    # ---- combined results table -------------------------------------------
    tbl = build_table(m1, m2, m3, HEADLINE, inter_name)
    print("\n" + "=" * 78)
    print("RESULTS TABLE  (M1 | M2 | M3)   *** p<.01  ** p<.05  * p<.10")
    print("=" * 78)
    print(tbl.to_string(index=False))
    print("Footnote: M1 uses HC1 heteroskedasticity-robust SE; M2/M3 cluster by "
          f"home_country. All three on the same {len(samp)}-row sample.")
    tbl.to_csv(REPDIR / "results_m1_m2_m3.csv", index=False)

    # ---- loop M3 over all four tones --------------------------------------
    print("\n" + "=" * 78)
    print("b3 BY TONE MEASURE  (M3 re-fit per tone, same sample)")
    print("=" * 78)
    by_tone = []
    print(f"  {'Tone':<13}{'b3 (pp)':>10}{'cluster p':>12}{'bootstrap p':>14}")
    for lab, tv in TONES.items():
        mt = fit(samp, tv, with_foreign=True, with_inter=True)
        iname = next(c for c in mt.params.index if ":foreign" in c)
        _, pb, _ = wild_cluster_boot(samp, tv)
        bc, pc = mt.params[iname], mt.pvalues[iname]
        by_tone.append({"tone": lab, "tone_var": tv, "b3": bc, "cluster_se": mt.bse[iname],
                        "cluster_p": pc, "bootstrap_p": pb})
        print(f"  {lab:<13}{bc:>+10.3f}{pc:>12.3f}{stars(pc):<3}{pb:>11.3f}{stars(pb)}")
    pd.DataFrame(by_tone).to_csv(REPDIR / "results_m3_by_tone.csv", index=False)

    # ---- diagnostics as warnings ------------------------------------------
    print("\n" + "=" * 78); print("DIAGNOSTICS")
    print("=" * 78)
    warnings.warn(f"Sample: {len(base)} have DV+tone+controls; dropping missing "
                  f"home_country costs {len(base) - len(samp)} rows (all foreign) "
                  f"-> N={len(samp)} used in M1/M2/M3.")
    warnings.warn(f"Clusters: {n_clusters}; largest is US with {us_size} obs "
                  f"({us_size / len(samp):.0%} of sample) -> imbalanced; hence the "
                  f"wild-cluster bootstrap on b3.")
    has_f = "foreign" in m3.params.index
    has_i = inter_name in m3.params.index
    warnings.warn(f"M3 contains standalone foreign={has_f} AND interaction={has_i} "
                  f"(both required; never drop the standalone).")
    # VIF on b1/b2/b3 terms
    _, Xm = dmatrices(fml(HEADLINE, True, True), samp, return_type="dataframe")
    cols = list(Xm.columns)
    vif_targets = {HEADLINE: "b1 tone", "foreign": "b2 foreign", inter_name: "b3 interaction"}
    vif_msgs = []
    for term, lab in vif_targets.items():
        v = variance_inflation_factor(Xm.values, cols.index(term))
        vif_msgs.append(f"{lab} VIF={v:.2f}")
    warnings.warn("Collinearity (VIF): " + "; ".join(vif_msgs) +
                  "  [>10 = concern; interaction VIF is naturally elevated].")

    # ---- results_full.txt --------------------------------------------------
    with open(REPDIR / "results_full.txt", "w", encoding="utf-8") as fh:
        fh.write("MODEL 2 — full summary (headline tone = uncertainty)\n")
        fh.write(str(m2.summary())); fh.write("\n\n" + "=" * 80 + "\n\n")
        fh.write("MODEL 3 — full summary (headline tone = uncertainty)\n")
        fh.write(str(m3.summary())); fh.write("\n\n" + "=" * 80 + "\n\n")
        fh.write("b3 by tone measure (coef, cluster p, bootstrap p):\n")
        fh.write(pd.DataFrame(by_tone).to_string(index=False))
        fh.write(f"\n\nb3 (uncertainty): cluster p={p3:.4f}, wild-cluster bootstrap "
                 f"p={p_boot:.4f}, B={B_BOOT}.\n")

    # ---- figures ----------------------------------------------------------
    fig1_two_slope(samp)
    fig2_coef(m3, HEADLINE, inter_name)
    fig3_density(samp)
    fig4_predicted(m3, samp, HEADLINE)
    fig5_tone_by_cohort(samp)
    print("\nWrote: reports/results_m1_m2_m3.csv, results_m3_by_tone.csv, results_full.txt")
    print("Wrote: figures/fig1..fig5 (300-dpi PNG)")


if __name__ == "__main__":
    main()
