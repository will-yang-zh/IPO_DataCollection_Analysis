"""STEP 1 -- QC fixes on analysis_final.csv -> analysis_clean.csv.

  1. firm_age > 100 are misparses (founding year pulled from company name /
     unrelated text). Set firm_age = NaN; record original in firm_age_qc_note.
     No guessed replacement.
  2. Add firm_age_low_confidence = (firm_age_source == 'prospectus_regex_fallback').
     Flag only, don't drop. Print count in core sample.
  3. Surface (don't fix) the ln_proceeds gaps for manual inspection.

Writes all original columns + the two new QC columns.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # project root (scripts/..)
SRC = ROOT / "data" / "final" / "analysis_final.csv"
OUT = ROOT / "data" / "final" / "analysis_clean.csv"


def main():
    df = pd.read_csv(SRC, dtype={"cik": str})
    n = len(df)
    fa = pd.to_numeric(df["firm_age"], errors="coerce")

    # --- 1. cap firm_age > 100 (misparse) ------------------------------------
    bad = fa > 100
    df["firm_age_qc_note"] = ""
    df.loc[bad, "firm_age_qc_note"] = ("capped: was " +
                                       fa[bad].astype("Int64").astype(str))
    df.loc[bad, "firm_age"] = np.nan
    print(f"firm_age: nulled {int(bad.sum())} rows with age > 100 (recorded in firm_age_qc_note)")
    for _, r in df[bad].iterrows():
        print(f"   - {r['cik']} {str(r['company_name'])[:34]:<34} {r['firm_age_qc_note']}")

    # --- 2. low-confidence (fallback-sourced) flag ---------------------------
    df["firm_age_low_confidence"] = (df["firm_age_source"] == "prospectus_regex_fallback")
    # "core sample" = rows usable for Model 1 (kept rows with a valid dependent var).
    core = df[df.get("keep_main", 1) == 1] if "keep_main" in df.columns else df
    core = core[pd.to_numeric(core["underpricing_w"], errors="coerce").notna()]
    n_lc = int(df["firm_age_low_confidence"].sum())
    n_lc_core = int(core["firm_age_low_confidence"].sum())
    print(f"\nfirm_age_low_confidence (fallback-sourced): {n_lc} total | "
          f"{n_lc_core} in core sample (n={len(core)})")

    # --- 3. surface ln_proceeds gaps (do NOT fix) ----------------------------
    gaps = df[df["ln_proceeds"].isna()]
    print(f"\nln_proceeds MISSING: {len(gaps)} rows ({100*len(gaps)/n:.1f}%) -- surfaced for review, not fixed")
    cols = ["cik", "company_name", "cohort", "gross_proceeds", "status_flags"]
    with pd.option_context("display.max_rows", None, "display.width", 200,
                           "display.max_colwidth", 60):
        print(gaps[cols].to_string(index=False))
    gaps[cols].to_csv(ROOT / "reports" / "review_ln_proceeds_gaps.csv", index=False)

    # --- save ----------------------------------------------------------------
    df.to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({len(df)} rows, {df.shape[1]} cols; +firm_age_qc_note, +firm_age_low_confidence)")


if __name__ == "__main__":
    main()
