"""Polished, dissertation-ready figures (seaborn) for the 2014-2025 sample.

Self-contained: re-fits the models it needs, so run order doesn't matter. This is
the SOURCE OF TRUTH for figures -- run it last to overwrite the quick black/white
versions emitted by the model scripts.

Style: seaborn whitegrid + the "Set2" qualitative palette (soft teal = domestic,
orange = foreign, pink = highlighted coefficient). Change PALETTE below to restyle
everything at once. Every figure spells out "N = number of IPOs" and annotates the
key numbers. 300-dpi PNG.

Run from project root:  python scripts/make_figures.py
Pass --footnotes to restore the grey take-away line under each figure; the
dissertation figures omit it.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)

# --- seaborn theme + palette (swap PALETTE to restyle all figures) ----------
PALETTE = "Set2"
sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95,
              rc={"axes.titleweight": "bold", "figure.dpi": 110, "savefig.dpi": 300,
                  "axes.titlesize": 13, "grid.alpha": 0.35})
_pal = sns.color_palette(PALETTE)
DOM, FOR, HL = _pal[0], _pal[1], _pal[3]      # teal, orange, pink
POS, NEG, GREY = _pal[0], _pal[1], "0.45"
NOTE = "N = number of IPOs in the estimation sample"

DV_RAW = "underpricing_w"
CORE = ["ln_proceeds_z", "firm_age_z", "tech_dummy",
        "sp500_pre15_return_z", "sp500_pre30_vol_z", "ln_rf_words_z"]
EXTRA = ["underwriter_rank_z", "overhang_adj_z"]
HEAD = "lm_uncertainty_pct_z"
CL = "home_country"; FE = "ipo_year"
TONE_PCT = {"Uncertainty": "lm_uncertainty_pct", "Negative": "lm_negative_pct",
            "Litigious": "lm_litigious_pct", "Strong-modal": "lm_strong_modal_pct"}

# --- measurement layer: dictionary vs transformer ---------------------------
# DICTC = dictionary (L&M) measures; BERTC = FinBERT measures. Keeping the two
# families on fixed colours across fig8-fig13 is what makes them readable as a set.
DICTC, BERTC = _pal[2], _pal[3]
BERT_NEG, BERT_NET = "bert_neg_share_z", "bert_net_tone_z"
LM_NEG = "lm_negative_pct_z"
# label -> (variable, family). Order is the order every panel is drawn in.
TONES6 = {
    "L&M Uncertainty":  (HEAD, "dict"),
    "L&M Negative":     (LM_NEG, "dict"),
    "L&M Litigious":    ("lm_litigious_pct_z", "dict"),
    "L&M Strong-modal": ("lm_strong_modal_pct_z", "dict"),
    "FinBERT negative": (BERT_NEG, "bert"),
    "FinBERT net tone": (BERT_NET, "bert"),
}
B_BOOT, SEED = 1999, 20260617          # identical to scripts/robustness.py


def save(fig, fname):
    """Save 300-dpi PNG with no writer metadata embedded in the file."""
    fig.savefig(FIG / fname, bbox_inches="tight",
                metadata={"Software": None, "Creation Time": None})
    plt.close(fig)


def wild_boot(d, fmlstr, term, B=B_BOOT, seed=SEED):
    """Wild cluster bootstrap-t p-value (Rademacher, H0 imposed).

    Same estimator, B and seed as scripts/robustness.py, so the p-values
    annotated on the figures reproduce the reported tables exactly.
    """
    from patsy import dmatrices
    y, X = dmatrices(fmlstr, d, return_type="dataframe")
    cols = list(X.columns)
    if term not in cols:
        return np.nan
    j = cols.index(term)
    X = X.values; y = y.values[:, 0]; n, k = X.shape
    codes, uniq = pd.factorize(d[CL].values); G = len(uniq)
    c = (G / (G - 1)) * ((n - 1) / (n - k))
    Xi = np.linalg.inv(X.T @ X); h = X @ Xi[j]

    def t_of(yv):
        bb = Xi @ (X.T @ yv); r = yv - X @ bb
        v = c * np.sum(np.bincount(codes, weights=h * r, minlength=G) ** 2)
        return bb[j] / np.sqrt(v)

    t0 = t_of(y)
    keep = [i for i in range(k) if i != j]; Xr = X[:, keep]
    br = np.linalg.solve(Xr.T @ Xr, Xr.T @ y); yh = Xr @ br; rr = y - yh
    rng = np.random.default_rng(seed)
    hits = sum(abs(t_of(yh + rng.choice([-1., 1.], size=G)[codes] * rr)) >= abs(t0)
               for _ in range(B))
    return (1 + hits) / (B + 1)


CTRL_LABEL = {HEAD: "Uncertain tone (b1)", "foreign": "Foreign (b2)",
              "ln_proceeds_z": "ln(proceeds)", "firm_age_z": "Firm age (z)",
              "tech_dummy": "Tech dummy", "sp500_pre15_return_z": "Mkt return pre-15d",
              "sp500_pre30_vol_z": "Mkt vol pre-30d", "ln_rf_words_z": "ln(RF words)"}


def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)


def load():
    d = pd.read_csv(ROOT / "data" / "final" / "analysis_clean.csv", low_memory=False)
    d["up_pct"] = d[DV_RAW] * 100.0
    fa = d["firm_age"].clip(d["firm_age"].quantile(.01), d["firm_age"].quantile(.99))
    d["firm_age_z"] = zscore(fa)
    d["underwriter_rank_z"] = zscore(d["underwriter_rank"])
    d["cohort_lbl"] = np.where(d["foreign"] == 1, "Foreign", "Domestic")
    samp = d.dropna(subset=["up_pct", HEAD, *CORE, CL, FE]).copy()
    return d, samp


def fml(tone, foreign=False, inter=False, controls=CORE):
    rhs = [tone] + (["foreign"] if foreign else []) + ([f"{tone}:foreign"] if inter else [])
    return "up_pct ~ " + " + ".join(rhs + controls + [f"C({FE})"])


def fit(d, tone=HEAD, foreign=False, inter=False, controls=CORE, cluster=True):
    m = smf.ols(fml(tone, foreign, inter, controls), d)
    return (m.fit(cov_type="cluster", cov_kwds={"groups": d[CL]}) if cluster
            else m.fit(cov_type="HC1"))


FOOTNOTES = "--footnotes" in sys.argv


def footnote(ax, text, dy=-0.16):
    """Grey take-away line under the axes (only with --footnotes). Push dy
    lower when the tick labels are two lines deep, or the note lands on top
    of them."""
    if FOOTNOTES:
        ax.text(0, dy, text, transform=ax.transAxes, fontsize=8, color="0.4")


# ============================ FIGURES =======================================
def fig1(samp):
    fig, ax = plt.subplots(figsize=(7.4, 5))
    handles = []
    for f, lab, col, mk in [(0, "Domestic", DOM, "o"), (1, "Foreign", FOR, "^")]:
        g = samp[samp.foreign == f]
        sns.regplot(data=g, x=HEAD, y="up_pct", ax=ax, marker=mk, color=col,
                    scatter_kws=dict(s=22, alpha=.35, edgecolor="none"),
                    line_kws=dict(lw=2.8), ci=95, truncate=True)
        b = np.polyfit(g[HEAD], g["up_pct"], 1)[0]
        handles.append(Line2D([], [], color=col, marker=mk, lw=2.8,
                              label=f"{lab}  (N = {len(g)};  slope {b:+.2f} pp/SD)"))
    ax.set_ylim(-60, 230)
    ax.set_xlabel("Uncertain tone  (z-score of L&M uncertainty word share)")
    ax.set_ylabel("Underpricing (percentage points)")
    ax.set_title("Underpricing vs uncertain tone, by issuer cohort")
    leg = ax.legend(handles=handles, title="N = number of IPOs", loc="upper right")
    leg.get_title().set_fontsize(8.5)
    footnote(ax, "Each point = one IPO; lines = OLS fit (+/-95% CI). Near-parallel slopes -> no foreign amplification.")
    sns.despine(ax=ax)
    fig.tight_layout(); save(fig, "fig1_two_slope_scatter.png")


def fig2(samp):
    m3 = fit(samp, foreign=True, inter=True)
    inter = next(c for c in m3.params.index if ":foreign" in c)
    terms = [inter, "foreign", HEAD, *CORE]
    labels = ["Tone x Foreign (b3)", "Foreign (b2)", "Uncertain tone (b1)",
              *[CTRL_LABEL[c] for c in CORE]]
    ci = m3.conf_int()
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    y = np.arange(len(terms))[::-1]
    for i, t in enumerate(terms):
        b = m3.params[t]; lo, hi = ci.loc[t]
        is_b3 = (t == inter)
        col = HL if is_b3 else (POS if b >= 0 else NEG)
        ax.errorbar(b, y[i], xerr=[[b - lo], [hi - b]], fmt="D" if is_b3 else "o",
                    color=col, ms=11 if is_b3 else 7, lw=2.4 if is_b3 else 1.6,
                    capsize=3, zorder=3 if is_b3 else 2,
                    markeredgecolor="0.2" if is_b3 else "none")
        ax.annotate(f"{b:+.2f}", (b, y[i]), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8.5, color="0.25",
                    fontweight="bold" if is_b3 else "normal")
    ax.axvline(0, color="0.35", ls="--", lw=1.1)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlabel("Effect on underpricing (pp), 95% clustered-SE CI")
    ax.set_title(f"Model 3 coefficients   (N = {int(m3.nobs)} IPOs)")
    handles = [Line2D([], [], color=HL, marker="D", lw=2.4, markeredgecolor="0.2", label="b3 = H2 interaction"),
               Line2D([], [], color=POS, marker="o", lw=1.6, label="positive"),
               Line2D([], [], color=NEG, marker="o", lw=1.6, label="negative")]
    ax.legend(handles=handles, loc="lower right", fontsize=8.5)
    footnote(ax, "Whisker crossing the dashed zero line = not significant. Clustered SEs "
             "shown; bootstrap p-values are reported in the text.")
    sns.despine(ax=ax)
    fig.tight_layout(); save(fig, "fig2_coefficient_plot.png")


def fig3_violin(samp):
    plot = samp.copy()
    fig, ax = plt.subplots(figsize=(7.2, 5))
    sns.violinplot(data=plot, x="cohort_lbl", y="up_pct", hue="cohort_lbl",
                   order=["Domestic", "Foreign"], palette=[DOM, FOR], inner="box",
                   cut=0, density_norm="width", legend=False, ax=ax)
    for i, lab in enumerate(["Domestic", "Foreign"]):
        m = plot.loc[plot.cohort_lbl == lab, "up_pct"].mean()
        ax.scatter(i, m, marker="D", color="white", edgecolor="0.1", zorder=6, s=55)
        ax.annotate(f"mean {m:.1f} pp", (i, m), xytext=(16, 0), textcoords="offset points",
                    va="center", fontsize=9, fontweight="bold", color="0.2")
    ns = plot.cohort_lbl.value_counts()
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Domestic\n(N = {ns['Domestic']})", f"Foreign\n(N = {ns['Foreign']})"])
    ax.set_xlabel(""); ax.set_ylabel("Underpricing (percentage points)")
    ax.set_ylim(-70, 180)
    ax.set_title("Underpricing distribution by cohort")
    footnote(ax, "Violin width = density of IPOs at that level. Box = middle 50% + median; diamond = mean.  " + NOTE)
    sns.despine(ax=ax)
    fig.tight_layout(); save(fig, "fig3_underpricing_by_cohort.png")


def fig4(d, samp):
    m3 = fit(samp, foreign=True, inter=True)
    inter = next(c for c in m3.params.index if ":foreign" in c)
    grid = np.linspace(samp[HEAD].quantile(.02), samp[HEAD].quantile(.98), 60)
    means = {c: samp[c].mean() for c in CORE}
    yr = int(samp[FE].mode().iloc[0])
    fig, ax = plt.subplots(figsize=(7.2, 5))
    handles = []
    for f, lab, col in [(0, "Domestic", DOM), (1, "Foreign", FOR)]:
        nd = pd.DataFrame({HEAD: grid, "foreign": f, FE: yr, **means})
        pr = m3.get_prediction(nd).summary_frame(alpha=0.05)
        ax.plot(grid, pr["mean"], color=col, lw=2.8)
        ax.fill_between(grid, pr["mean_ci_lower"], pr["mean_ci_upper"], color=col, alpha=.18)
        slope = m3.params[HEAD] + (m3.params[inter] if f else 0)
        n = int((samp.foreign == f).sum())
        handles.append(Line2D([], [], color=col, lw=2.8, label=f"{lab}  (N = {n};  slope {slope:+.2f} pp/SD)"))
    ax.set_xlabel("Uncertain tone (z-score)"); ax.set_ylabel("Predicted underpricing (pp)")
    ax.set_title(f"Predicted underpricing vs uncertain tone\n(controls at means, year {yr})")
    leg = ax.legend(handles=handles, title="N = number of IPOs", loc="upper left")
    leg.get_title().set_fontsize(8.5)
    footnote(ax, "Lines = model prediction; shaded = 95% CI. Parallel lines + overlapping bands -> same tone effect for both cohorts.")
    sns.despine(ax=ax)
    fig.tight_layout(); save(fig, "fig4_predicted_underpricing.png")


def fig5(samp):
    long = samp.melt(id_vars=["cohort_lbl"], value_vars=list(TONE_PCT.values()),
                     var_name="tone_var", value_name="share")
    inv = {v: k for k, v in TONE_PCT.items()}
    long["Tone"] = long["tone_var"].map(inv)
    long["share_pct"] = long["share"] * 100
    # Two panels: the dictionary measures share a word-share scale (~0.5-4%); the
    # transformer measure is a SENTENCE share (~36%) and needs its own axis.
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6),
                             gridspec_kw={"width_ratios": [2.5, 1]})
    ax = axes[0]
    sns.barplot(data=long, x="Tone", y="share_pct", hue="cohort_lbl",
                order=list(TONE_PCT.keys()), hue_order=["Domestic", "Foreign"],
                palette=[DOM, FOR], errorbar=("ci", 95), capsize=.12, err_kws={"lw": 1.3}, ax=ax)
    ns = samp.cohort_lbl.value_counts()
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=DOM, label=f"Domestic (N = {ns['Domestic']})"),
                       Patch(facecolor=FOR, label=f"Foreign (N = {ns['Foreign']})")],
              title="N = number of IPOs", loc="upper right")
    ax.get_legend().get_title().set_fontsize(8.5)
    ax.set_xlabel(""); ax.set_ylabel("Mean word share (% of L&M-classified words)")
    ax.set_title("A.  L&M dictionary (word shares)", fontsize=11)
    sns.despine(ax=ax)

    ax = axes[1]
    bl = samp.melt(id_vars=["cohort_lbl"], value_vars=["bert_neg_share"],
                   var_name="m", value_name="share")
    bl["share_pct"] = bl["share"] * 100
    bl["Measure"] = "FinBERT\nnegative"
    sns.barplot(data=bl, x="Measure", y="share_pct", hue="cohort_lbl",
                hue_order=["Domestic", "Foreign"], palette=[DOM, FOR],
                errorbar=("ci", 95), capsize=.12, err_kws={"lw": 1.3}, ax=ax, legend=False)
    ax.set_xlabel(""); ax.set_ylabel("Mean sentence share (%)")
    ax.set_title("B.  FinBERT (sentence shares)", fontsize=11)
    sns.despine(ax=ax)

    fig.suptitle("Filing tone composition by cohort (mean +/- 95% CI)",
                 fontweight="bold", fontsize=13)
    footnote(axes[0], "Context, not a result: are foreign filings tonally different to begin "
                      "with? Both instruments say only modestly -- and they agree on the direction.")
    fig.tight_layout(); save(fig, "fig5_tone_by_cohort.png")


def _dotwhisker(specs, xlabel, title, fname, note):
    """specs: list of (label, coef, lo, hi, colour, highlight)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, (lab, b, lo, hi, col, hl) in enumerate(specs):
        y = len(specs) - 1 - i
        ax.errorbar(b, y, xerr=[[b - lo], [hi - b]], fmt="D" if hl else "o", color=col,
                    ms=11 if hl else 7, lw=2.4 if hl else 1.6, capsize=4,
                    markeredgecolor="0.2" if hl else "none")
        ax.annotate(f"{b:+.2f}", (b, y), xytext=(0, 11), textcoords="offset points",
                    ha="center", fontsize=9, color="0.25", fontweight="bold")
    ax.axvline(0, color="0.35", ls="--", lw=1.1)
    ax.set_yticks(range(len(specs))); ax.set_yticklabels([s[0] for s in specs][::-1])
    # headroom so the value printed above the top row clears the title
    ax.set_ylim(-0.55, len(specs) - 1 + 0.55)
    ax.set_xlabel(xlabel); ax.set_title(title, pad=12)
    footnote(ax, note, dy=-0.22)
    sns.despine(ax=ax)
    fig.tight_layout(); save(fig, fname)


def fig6(d, samp):
    F = samp[samp.foreign == 1]; D = samp[samp.foreign == 0]
    mF = fit(F, cluster=True)
    mD = smf.ols(fml(HEAD), D).fit(cov_type="HC1")
    mP = smf.ols(fml(HEAD), samp).fit(cov_type="HC1")
    specs = []
    for lab, m, col, hl in [(f"Foreign-only\n(N = {int(mF.nobs)}, cluster SE)", mF, FOR, True),
                            (f"Domestic-only\n(N = {int(mD.nobs)}, HC1 SE)", mD, DOM, False),
                            (f"Pooled\n(N = {int(mP.nobs)}, HC1 SE)", mP, GREY, False)]:
        lo, hi = m.conf_int().loc[HEAD]
        specs.append((lab, m.params[HEAD], lo, hi, col, hl))
    _dotwhisker(specs, "Uncertain-tone slope b1 (pp per SD), 95% CI",
                "Tone-underpricing slope: where it is estimated", "fig6_foreign_slope.png",
                "Same effect, three sub-samples. Similar size + whiskers cross zero = same (marginal) effect everywhere.")


def fig7(d, samp):
    n4 = samp.dropna(subset=EXTRA).copy()
    inter = f"{HEAD}:foreign"
    m3f = fit(samp, foreign=True, inter=True)
    m3r = fit(n4, foreign=True, inter=True)
    m4 = fit(n4, foreign=True, inter=True, controls=CORE + EXTRA)
    specs = []
    for lab, m, hl in [(f"M3 full\n(N = {int(m3f.nobs)})", m3f, False),
                       (f"M3 on M4 sample\n(N = {int(m3r.nobs)})", m3r, False),
                       (f"M4 +UW +overhang\n(N = {int(m4.nobs)})", m4, True)]:
        lo, hi = m.conf_int().loc[inter]
        specs.append((lab, m.params[inter], lo, hi, HL if hl else GREY, hl))
    _dotwhisker(specs, "b3 = Tone x Foreign (pp/SD), 95% clustered CI",
                "H2 interaction across specifications", "fig7_m4_b3.png",
                "b3 stays on zero and the whisker widens as the foreign cell shrinks -> no amplification, just noise.")


# ================== MEASUREMENT LAYER: DICTIONARY vs FinBERT =================
def fig8_m1_panel(samp):
    """M1 tone coefficient for all six measures, HC1 CI + bootstrap p."""
    rows = []
    for lab, (v, fam) in TONES6.items():
        m = smf.ols(fml(v), samp).fit(cov_type="HC1")
        lo, hi = m.conf_int().loc[v]
        rows.append((lab, fam, m.params[v], lo, hi, wild_boot(samp, fml(v), v)))
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    y = np.arange(len(rows))[::-1]
    for i, (lab, fam, b, lo, hi, pb) in enumerate(rows):
        col = BERTC if fam == "bert" else DICTC
        big = fam == "bert"
        ax.errorbar(b, y[i], xerr=[[b - lo], [hi - b]], fmt="D" if big else "o",
                    color=col, ms=10 if big else 7, lw=2.3 if big else 1.6,
                    capsize=3.5, markeredgecolor="0.2" if big else "none",
                    zorder=3 if big else 2)
        ax.annotate(f"{b:+.2f}", (b, y[i]), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=8.5, color="0.25",
                    fontweight="bold" if big else "normal")
    ax.axvline(0, color="0.35", ls="--", lw=1.1)
    ax.set_yticks(y[::-1]); ax.set_yticklabels([r[0] for r in rows][::-1])
    # reserve a clear column on the right for the bootstrap p labels, so they
    # never sit on top of a whisker
    lo_x = min(r[3] for r in rows); hi_x = max(r[4] for r in rows)
    span = hi_x - lo_x
    ax.set_xlim(lo_x - .08 * span, hi_x + .42 * span)
    xlab = hi_x + .06 * span
    for i, (lab, fam, b, lo, hi, pb) in enumerate(rows):
        ax.annotate(f"boot p = {pb:.2f}", (xlab, y[i]), xytext=(0, -3),
                    textcoords="offset points", ha="left", fontsize=8.5,
                    color="0.3" if pb >= .10 else "0.15",
                    fontweight="normal" if pb >= .10 else "bold")
    ax.set_xlabel("Tone coefficient b1 (pp of underpricing per 1 SD), 95% HC1 CI")
    ax.set_title(f"Model 1: every tone measure, same sample  (N = {int(len(samp))} IPOs)")
    ax.legend(handles=[Line2D([], [], color=DICTC, marker="o", lw=1.6, label="L&M dictionary"),
                       Line2D([], [], color=BERTC, marker="D", lw=2.3,
                              markeredgecolor="0.2", label="FinBERT transformer")],
              loc="upper left", fontsize=8.5, framealpha=.95)
    footnote(ax, "FinBERT gives the largest coefficient of any measure – and the weakest "
                 "bootstrap p. No measure clears 10%.", dy=-0.22)
    sns.despine(ax=ax)
    fig.tight_layout(); save(fig, "fig8_m1_tone_panel.png")


def fig9_inference_gap(samp):
    """The three p-values side by side: why the bootstrap changes the verdict."""
    rows = []
    for lab, (v, fam) in TONES6.items():
        f = fml(v)
        mc = smf.ols(f, samp).fit(cov_type="cluster", cov_kwds={"groups": samp[CL]})
        mh = smf.ols(f, samp).fit(cov_type="HC1")
        rows.append((lab, fam, mc.pvalues[v], mh.pvalues[v], wild_boot(samp, f, v)))
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    y = np.arange(len(rows))[::-1]
    styles = [("Clustered SE", "s", GREY), ("HC1 robust SE", "o", DICTC),
              ("Wild cluster bootstrap", "D", BERTC)]
    for i, (lab, fam, pc, ph, pb) in enumerate(rows):
        ax.plot([pc, pb], [y[i], y[i]], color="0.75", lw=1.4, zorder=1)
        for p, (nm, mk, col) in zip((pc, ph, pb), styles):
            ax.scatter(p, y[i], marker=mk, s=95 if mk == "D" else 62, color=col,
                       edgecolor="0.2" if mk == "D" else "none", zorder=3)
    ax.axvline(.05, color=NEG, ls="--", lw=1.2)
    ax.axvline(.10, color="0.5", ls=":", lw=1.2)
    for xv, txt, col in [(.05, "5%", NEG), (.10, "10%", "0.45")]:
        ax.annotate(txt, xy=(xv, 1.012), xycoords=("data", "axes fraction"),
                    fontsize=8.5, color=col, ha="center", annotation_clip=False)
    ax.set_xscale("log")
    ax.set_xlim(8e-5, 1.9)
    ax.set_yticks(y[::-1]); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlabel("p-value (log scale)")
    ax.set_title("The same coefficients under three standard errors", pad=16)
    # centre-left is the only region no marker occupies
    ax.legend(handles=[Line2D([], [], color=c, marker=m, lw=0, ms=9,
                              markeredgecolor="0.2" if m == "D" else "none", label=n)
                       for n, m, c in styles], loc="center left", fontsize=8.5,
              framealpha=.95)
    footnote(ax, "One cluster (US) holds 72% of the sample, so the clustered SE is far too "
                 "small. Only the bootstrap is valid; every measure moves right.", dy=-0.23)
    sns.despine(ax=ax)
    fig.tight_layout(); save(fig, "fig9_inference_gap.png")


def fig10_validity():
    """Convergent validity: does the transformer measure what the dictionary does?"""
    b = pd.read_csv(ROOT / "data" / "interim" / "bert_tone.csv", dtype={"cik": str})
    l = pd.read_csv(ROOT / "data" / "interim" / "risk_tone.csv", dtype={"cik": str})
    m = b.merge(l, on="cik", how="inner")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    for ax, (xv, xlab) in zip(axes, [("lm_negative_pct", "L&M negative word share (%)"),
                                     ("lm_uncertainty_pct", "L&M uncertainty word share (%)")]):
        x = m[xv] * 100
        r = np.corrcoef(x, m["bert_neg_share"])[0, 1]
        sns.regplot(x=x, y=m["bert_neg_share"], ax=ax, color=BERTC,
                    scatter_kws=dict(s=16, alpha=.30, edgecolor="none"),
                    line_kws=dict(lw=2.6, color="0.25"), ci=95)
        ax.set_xlabel(xlab)
        ax.annotate(f"r = {r:.3f}\n$r^2$ = {r**2:.2f}", (.04, .93), xycoords="axes fraction",
                    va="top", fontsize=10, fontweight="bold", color="0.2",
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.7"))
        sns.despine(ax=ax)
    axes[0].set_ylabel("FinBERT negative sentence share")
    fig.suptitle(f"FinBERT negativity against the dictionary  (N = {len(m)} filings)",
                 fontweight="bold", fontsize=13)
    footnote(axes[0], "Inside the pre-registered [0.15, 0.90] band: related constructs, "
                      "different instruments -- roughly half the variance is unshared.")
    fig.tight_layout(); save(fig, "fig10_measure_validity.png")


def fig11_sentence_labels():
    """What the transformer actually saw: 913,760 sentences, two scorers."""
    src = {"yiyanghkust/finbert-tone\n(primary)": "bert_tone.csv",
           "ProsusAI/finbert\n(robustness)": "bert_tone_prosus.csv"}
    rows = []
    for lab, f in src.items():
        t = pd.read_csv(ROOT / "data" / "interim" / f)
        tot = t[["bert_neg_n", "bert_pos_n", "bert_neu_n"]].sum().sum()
        rows.append((lab, t.bert_neg_n.sum() / tot, t.bert_neu_n.sum() / tot,
                     t.bert_pos_n.sum() / tot, tot))
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    cats = [("Negative", NEG), ("Neutral", "0.72"), ("Positive", POS)]
    for i, (lab, neg, neu, pos, tot) in enumerate(rows):
        left = 0.0
        for share, (nm, col) in zip((neg, neu, pos), cats):
            ax.barh(i, share * 100, left=left * 100, color=col, edgecolor="white", lw=1.2)
            if share > .06:                       # fits inside the segment
                ax.annotate(f"{share*100:.1f}%", (left * 100 + share * 50, i),
                            ha="center", va="center", fontsize=9.5, fontweight="bold",
                            color="white" if nm != "Neutral" else "0.25")
            else:                                 # thin slice -> label outside
                ax.annotate(f"{share*100:.1f}%", (100, i), xytext=(6, 0),
                            textcoords="offset points", ha="left", va="center",
                            fontsize=9, fontweight="bold", color=col)
            left += share
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlim(0, 108); ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of scored sentences (%)")
    ax.set_title(f"Sentence-level tone of the Risk Factors corpus "
                 f"({rows[0][4]:,} sentences)")
    ax.legend(handles=[Line2D([], [], color=c, lw=8, label=n) for n, c in cats],
              loc="upper center", bbox_to_anchor=(.5, -.30), ncol=3, fontsize=9,
              frameon=False)
    ax.grid(False)
    footnote(ax, "Neutral dominates and positive is scarce, as expected of risk prose. "
                 "Both checkpoints agree on the ordering.", dy=-0.60)
    sns.despine(ax=ax, left=True)
    fig.tight_layout(); save(fig, "fig11_sentence_labels.png")


def fig12_survivorship(d, samp):
    """Panel A: the selection problem. Panel B: what it does to the coefficient."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    surv = pd.read_csv(ROOT / "reports" / "survivorship_by_year.csv")
    ax = axes[0]
    ax.plot(surv.yr, surv.in_scope_priced_rate * 100, "-o", color=FOR, lw=2.6, ms=6)
    ax.axvspan(2013.5, 2018.5, color=NEG, alpha=.10)
    ax.annotate("2014–2018\nsurvivor window", (2016, 88), ha="center", fontsize=9,
                color="0.3", fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_xlabel("IPO year"); ax.set_ylabel("In-scope IPOs with a first-day price (%)")
    ax.set_title("A.  Price coverage rises through the window")
    sns.despine(ax=ax)

    ax = axes[1]
    specs = []
    for lab, v, fam in [("L&M Uncertainty", HEAD, "dict"), ("FinBERT negative", BERT_NEG, "bert")]:
        for per, sub in [("2014–2018", samp[samp.ipo_year <= 2018]),
                         ("2019–2025", samp[samp.ipo_year >= 2019])]:
            m = smf.ols(fml(v), sub).fit(cov_type="HC1")
            lo, hi = m.conf_int().loc[v]
            specs.append((f"{lab}\n{per}  (N = {int(m.nobs)})", m.params[v], lo, hi,
                          BERTC if fam == "bert" else DICTC, per.endswith("2018")))
    y = np.arange(len(specs))[::-1]
    for i, (lab, b, lo, hi, col, early) in enumerate(specs):
        ax.errorbar(b, y[i], xerr=[[b - lo], [hi - b]], fmt="s" if early else "o",
                    color=col, ms=9 if early else 7, lw=2.2, capsize=3.5,
                    markeredgecolor="0.2" if early else "none",
                    alpha=1.0 if early else .75)
        ax.annotate(f"{b:+.2f}", (b, y[i]), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=8.5, color="0.25")
    ax.axvline(0, color="0.35", ls="--", lw=1.1)
    ax.set_yticks(y[::-1]); ax.set_yticklabels([s[0] for s in specs][::-1], fontsize=8.5)
    ax.set_ylim(-0.55, len(specs) - 1 + 0.55)
    ax.set_xlabel("Tone coefficient b1 (pp per SD), 95% HC1 CI")
    ax.set_title("B.  The dictionary effect lives in the survivor cell", pad=12)
    sns.despine(ax=ax)
    footnote(axes[0], "Delisted and acquired issuers lose their price history, so the early "
                      "years are a survivor sample.")
    fig.tight_layout(); save(fig, "fig12_survivorship.png")


def fig13_horse_races(samp):
    """Standalone vs joint coefficients: which measure survives the other?"""
    races = [("Case A: L&M uncertainty vs FinBERT", HEAD, "L&M uncertainty", BERT_NEG),
             ("Case B: L&M negativity vs FinBERT", LM_NEG, "L&M negative", BERT_NEG)]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    for ax, (title, lmv, lmlab, bv) in zip(axes, races):
        joint = "up_pct ~ " + " + ".join([lmv, bv] + CORE + [f"C({FE})"])
        mj = smf.ols(joint, samp).fit(cov_type="HC1")
        for v, lab, col in [(lmv, lmlab, DICTC), (bv, "FinBERT negative", BERTC)]:
            solo = smf.ols(fml(v), samp).fit(cov_type="HC1").params[v]
            both = mj.params[v]
            ax.plot([0, 1], [solo, both], "-o", color=col, lw=2.8, ms=9,
                    markeredgecolor="0.25")
            ax.annotate(f"{solo:+.2f}", (0, solo), xytext=(-8, 0), ha="right",
                        textcoords="offset points", fontsize=9, color="0.25")
            ax.annotate(f"{both:+.2f}", (1, both), xytext=(8, 0), ha="left",
                        textcoords="offset points", fontsize=9, fontweight="bold",
                        color="0.2")
            pb = wild_boot(samp, joint, v)
            ax.annotate(f"boot p = {pb:.2f}", (1, both), xytext=(8, -13), ha="left",
                        textcoords="offset points", fontsize=8, color="0.45")
        ax.axhline(0, color="0.35", ls="--", lw=1.1)
        ax.set_xlim(-.55, 1.75); ax.set_xticks([0, 1])
        ax.set_xticklabels(["alone\n(Model 1)", "together\n(joint model)"])
        ax.set_ylim(-1.4, 4.4)
        ax.set_title(title, fontsize=11)
        sns.despine(ax=ax)
    axes[0].set_ylabel("Tone coefficient (pp per SD)")
    axes[0].legend(handles=[Line2D([], [], color=DICTC, marker="o", lw=2.8, label="L&M dictionary"),
                            Line2D([], [], color=BERTC, marker="o", lw=2.8, label="FinBERT")],
                   loc="lower left", fontsize=8.5, framealpha=.95)
    fig.suptitle(f"Comparing models: dictionary against transformer  (N = {len(samp)} IPOs)",
                 fontweight="bold", fontsize=13)
    footnote(axes[0], "The dictionary term collapses when FinBERT is added; FinBERT holds its "
                      "slope. Neither is distinguishable from zero.", dy=-0.30)
    fig.tight_layout(); save(fig, "fig13_horse_races.png")


def main():
    d, samp = load()
    print(f"seaborn palette '{PALETTE}' | sample {len(samp)} IPOs "
          f"({(samp.foreign==0).sum()} dom / {(samp.foreign==1).sum()} for)")
    fig1(samp); fig2(samp); fig3_violin(samp); fig4(d, samp)
    fig5(samp); fig6(d, samp); fig7(d, samp)
    print("  fig1-7 done (L&M headline). Now the measurement layer ...")
    fig8_m1_panel(samp); fig9_inference_gap(samp); fig10_validity()
    fig11_sentence_labels(); fig12_survivorship(d, samp); fig13_horse_races(samp)
    print("Wrote seaborn figures/fig1..fig13.")


if __name__ == "__main__":
    main()
