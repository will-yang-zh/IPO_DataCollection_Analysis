"""Build analysis_zero_final.csv and analysis_zero_clean.csv.

The zero-missing sample is a subset of the usable sample, so rather than re-run
enrichment/finalise/clean on it, we COPY the issuer-level enrichment + QC fields
(tech_dummy, firm_age, underwriter_rank, home_country, flags, QC notes) from
analysis_final / analysis_clean onto analysis_zero by CIK.

Kept as-is from analysis_zero: the tone, winsorise (_w) and z-score (_z) columns
-- those are sample-dependent and were already computed on the 521-row zero
sample, so they must NOT be overwritten with the 818-row sample's values.

Inner-join on the final/clean CIK set, so the same rows excluded downstream
(the 2 overhang data-error rows) are dropped from the zero variants too.

  data/final/analysis_zero_final.csv  <- analysis_zero + analysis_final fields
  data/final/analysis_zero_clean.csv  <- analysis_zero + analysis_clean fields
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ZERO = ROOT / "data" / "interim" / "analysis_zero.csv"
FINAL = ROOT / "data" / "final" / "analysis_final.csv"
CLEAN = ROOT / "data" / "final" / "analysis_clean.csv"
OUT_FINAL = ROOT / "data" / "final" / "analysis_zero_final.csv"
OUT_CLEAN = ROOT / "data" / "final" / "analysis_zero_clean.csv"


def build(zero: pd.DataFrame, donor: pd.DataFrame, out: Path, label: str):
    add = [c for c in donor.columns if c not in zero.columns]
    merged = zero.merge(donor[["cik"] + add], on="cik", how="inner")
    dropped = sorted(set(zero.cik) - set(donor.cik))
    merged.to_csv(out, index=False)
    print(f"{label}: {len(zero)} zero rows -> {len(merged)} (copied {len(add)} fields; "
          f"dropped {len(dropped)} not in donor) -> {out.name}")
    return dropped


def main():
    zero = pd.read_csv(ZERO, dtype={"cik": str});  zero["cik"] = zero.cik.str.zfill(10)
    final = pd.read_csv(FINAL, dtype={"cik": str}); final["cik"] = final.cik.str.zfill(10)
    clean = pd.read_csv(CLEAN, dtype={"cik": str}); clean["cik"] = clean.cik.str.zfill(10)

    d1 = build(zero, final, OUT_FINAL, "analysis_zero_final")
    d2 = build(zero, clean, OUT_CLEAN, "analysis_zero_clean")
    dropped = sorted(set(d1) | set(d2))
    if dropped:
        names = final.set_index("cik")  # may not contain them; fall back to zero
        for cik in dropped:
            nm = zero.loc[zero.cik == cik, "company_name"].iloc[0]
            print(f"   dropped (not in final/clean = data-error exclusion): {cik} {nm}")
    print("\ncohort split (zero_final):")
    zf = pd.read_csv(OUT_FINAL, dtype={"cik": str})
    print(zf.cohort.value_counts().to_string())


if __name__ == "__main__":
    main()
