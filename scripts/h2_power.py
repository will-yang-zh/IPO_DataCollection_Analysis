"""H2 precision/power diagnostics for the tone x foreign interaction (b3).

Answers whether the b3 = +0.02 (bootstrap p = 0.991) result is a precise null
or an underpowered one. Three parts, all on the exact M3 spec of models_23.py:

  A. Overfitting / collinearity: k vs n, VIF, condition number, PRESS R2.
  B. Test-inverted 95% CI for b3: grid-test H0: b3 = d0 with the same
     restricted wild cluster bootstrap-t used for the headline p-value.
  C. Power simulation: inject synthetic b3 into a cluster-wild DGP built from
     the restricted fit, run the full WCB test each rep, report rejection
     rates -> minimum detectable effect (MDE).

Run from project root:  python scripts/h2_power.py
Writes reports/h2_power_curve.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import dmatrices
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parent.parent
REPDIR = ROOT / "reports"

# --- spec: identical to models_23.py ----------------------------------------
DV_RAW = "underpricing_w"
CONTROLS = ["ln_proceeds_z", "firm_age_z", "tech_dummy",
            "sp500_pre15_return_z", "sp500_pre30_vol_z", "ln_rf_words_z"]
HEADLINE = "lm_uncertainty_pct_z"
CLUSTER = "home_country"
FE = "ipo_year"
SEED = 12345
NSIM, BPOW, BCI = 400, 399, 999


def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)


df = pd.read_csv(ROOT / "data" / "final" / "analysis_clean.csv")
df["up_pct"] = df[DV_RAW] * 100.0
fa = df["firm_age"].clip(df["firm_age"].quantile(.01), df["firm_age"].quantile(.99))
df["firm_age_z"] = zscore(fa)
samp = (df.dropna(subset=["up_pct", HEADLINE, *CONTROLS])
          .dropna(subset=[CLUSTER, FE]).copy())

FML = ("up_pct ~ " + HEADLINE + " + foreign + " + f"{HEADLINE}:foreign + "
       + " + ".join(CONTROLS) + f" + C({FE})")

m3 = smf.ols(FML, data=samp).fit(cov_type="cluster",
                                 cov_kwds={"groups": samp[CLUSTER]})
inter = next(c for c in m3.params.index if ":foreign" in c)
b3, se3 = m3.params[inter], m3.bse[inter]
b1 = m3.params[HEADLINE]

y_df, X_df = dmatrices(FML, samp, return_type="dataframe")
cols = list(X_df.columns)
j = cols.index(inter)
X = X_df.values
y = y_df.values[:, 0]
n, k = X.shape
codes, uniq = pd.factorize(samp[CLUSTER].values)
G = len(uniq)
c_ss = (G / (G - 1)) * ((n - 1) / (n - k))

XtX_inv = np.linalg.inv(X.T @ X)
h = X @ XtX_inv[j]                      # b3_hat = h . y
Mg = np.zeros((G, n))                   # cluster aggregation matrix
Mg[codes, np.arange(n)] = 1.0
inter_col = X[:, j]

print("=" * 78)
print("SETUP  (exact M3 spec, same sample as models_23.py)")
print("=" * 78)
print(f"  N = {n}, foreign = {int(samp['foreign'].sum())}, clusters G = {G} "
      f"(US cluster = {int((samp[CLUSTER] == 'US').sum())} obs)")
print(f"  b3 = {b3:+.4f}, cluster SE = {se3:.3f}, analytic 95% CI = "
      f"[{b3 - 1.96 * se3:+.2f}, {b3 + 1.96 * se3:+.2f}]")
print(f"  b1 (domestic tone slope) = {b1:+.3f} pp/SD")

# ============================ A. OVERFITTING =================================
print("\n" + "=" * 78)
print("A. OVERFITTING / COLLINEARITY DIAGNOSTICS")
print("=" * 78)
print(f"  parameters k = {k}, obs n = {n}  ->  n/k = {n / k:.0f} obs per parameter")
print(f"  adj R2 = {m3.rsquared_adj:.3f}  (R2 = {m3.rsquared:.3f})")
for term, lab in [(HEADLINE, "b1 tone"), ("foreign", "b2 foreign"),
                  (inter, "b3 interaction")]:
    v = variance_inflation_factor(X, cols.index(term))
    print(f"  VIF {lab:<15} = {v:6.2f}")
cond = np.linalg.cond(X_df.drop(columns="Intercept", errors="ignore").values)
print(f"  condition number (no intercept) = {cond:.1f}")
lev = np.sum(X * (X @ XtX_inv), axis=1)
resid_full = y - X @ (XtX_inv @ (X.T @ y))
press = np.sum((resid_full / (1 - lev)) ** 2)
r2_press = 1 - press / np.sum((y - y.mean()) ** 2)
print(f"  PRESS R2 (approx out-of-sample) = {r2_press:.3f} vs in-sample "
      f"{m3.rsquared:.3f}  -> shrinkage {m3.rsquared - r2_press:.3f}")

# ---- shared WCB machinery (vectorized over B) -------------------------------
def wcb_pvalue(y_vec, B, rng):
    """Restricted wild cluster bootstrap-t p for H0: b3 = 0."""
    beta = XtX_inv @ (X.T @ y_vec)
    resid = y_vec - X @ beta
    S = Mg @ (h * resid)
    t_orig = beta[j] / np.sqrt(c_ss * np.sum(S ** 2))

    keep = [i for i in range(k) if i != j]
    Xr = X[:, keep]
    beta_r = np.linalg.solve(Xr.T @ Xr, Xr.T @ y_vec)
    yhat_r = Xr @ beta_r
    resid_r = y_vec - yhat_r

    Wc = rng.choice([-1.0, 1.0], size=(G, B))
    Ystar = yhat_r[:, None] + Wc[codes, :] * resid_r[:, None]     # n x B
    Betas = XtX_inv @ (X.T @ Ystar)                               # k x B
    Resid = Ystar - X @ Betas
    Sb = Mg @ (h[:, None] * Resid)                                # G x B
    t_boot = Betas[j] / np.sqrt(c_ss * np.sum(Sb ** 2, axis=0))
    return (1 + np.sum(np.abs(t_boot) >= abs(t_orig))) / (B + 1)


# ==================== B. BOOTSTRAP-INVERTED CI FOR b3 ========================
print("\n" + "=" * 78)
print(f"B. WILD-CLUSTER-BOOTSTRAP 95% CI FOR b3 (test inversion, B={BCI})")
print("=" * 78)
grid = np.arange(-14.0, 14.01, 0.5)
acc = [d0 for d0 in grid
       if wcb_pvalue(y - d0 * inter_col, B=BCI,
                     rng=np.random.default_rng(SEED + int(d0 * 100) + 800)) > 0.05]
ci_lo, ci_hi = (min(acc), max(acc)) if acc else (np.nan, np.nan)
edge = " (HIT GRID EDGE — widen grid)" if acc and (ci_lo <= grid[0] or ci_hi >= grid[-1]) else ""
print(f"  bootstrap 95% CI for b3 = [{ci_lo:+.1f}, {ci_hi:+.1f}] pp/SD "
      f"(grid step 0.5){edge}")
print(f"  benchmarks: +b1 = {b1:+.2f} (slope doubles) in CI: {ci_lo <= b1 <= ci_hi};  "
      f"-b1 = {-b1:+.2f} (slope erased) in CI: {ci_lo <= -b1 <= ci_hi}")

# ==================== C. POWER SIMULATION ====================================
print("\n" + "=" * 78)
print(f"C. POWER OF THE WCB TEST  (DGP: restricted fit + injected b3 + "
      f"cluster-wild errors; nsim={NSIM}, B={BPOW}, alpha=.05)")
print("=" * 78)
keep = [i for i in range(k) if i != j]
Xr_ = X[:, keep]
beta_r0 = np.linalg.solve(Xr_.T @ Xr_, Xr_.T @ y)
yhat0 = Xr_ @ beta_r0
resid0 = y - yhat0

effects = [0.0, 1.0, 2.0, abs(b1), 3.0, 4.0, 5.0, 6.0, 7.0, 9.0, 12.0]
rows = []
for d in effects:
    rng_d = np.random.default_rng(SEED + int(d * 1000))
    rej = sum(wcb_pvalue(yhat0 + d * inter_col
                         + rng_d.choice([-1.0, 1.0], size=G)[codes] * resid0,
                         B=BPOW, rng=rng_d) < 0.05
              for _ in range(NSIM))
    rows.append({"b3_true": d, "power": rej / NSIM})
    print(f"  b3 = {d:+5.2f} pp/SD  ({d / abs(b1):4.1f} x b1)   power = {rej / NSIM:5.1%}")

pw = pd.DataFrame(rows)
above = pw[pw.power >= 0.80]
if len(above):
    lo_row = pw[pw.power < 0.80].iloc[-1]
    hi_row = above.iloc[0]
    mde = lo_row.b3_true + (0.80 - lo_row.power) * (hi_row.b3_true - lo_row.b3_true) \
        / (hi_row.power - lo_row.power)
    print(f"\n  MDE (80% power) ~= {mde:.1f} pp/SD = {mde / abs(b1):.1f} x b1 ({b1:+.2f})")
else:
    print(f"\n  MDE (80% power) beyond +{max(effects):.0f} pp/SD grid")
print(f"  naive analytic MDE = 2.8 x SE = {2.8 * se3:.1f} pp/SD")

pw.to_csv(REPDIR / "h2_power_curve.csv", index=False)
print("\nWrote reports/h2_power_curve.csv")
