"""Finalize the enriched dataset: (1) re-extract home_country with the shell
guard, (2) apply principled, FLAGGED exclusions, (3) emit analysis_final.csv.

Philosophy: delete only what is a genuine data error or structurally not an
operating-company IPO. Do NOT delete legitimate small/foreign issuers on a
size threshold -- offer price is correlated with the `foreign` treatment, so
filtering on it would bias the H2 test. Those get a flag (micro_cap / thin_float)
so robustness checks can drop them, but they stay in the main sample. Return
outliers are handled by winsorising, not row deletion.

Hard exclusions (keep_main = False):
  - data_error : overhang_adj > 50  (share-count parse error: shares_offered
                 mis-read -> impossible float; e.g. HUHUTECH 50k shares)

Flags only (kept in main sample):
  - micro_cap   : offer_price < 5 OR gross_proceeds < $5m
  - thin_float  : overhang_adj > 30 (real but extreme small-float IPOs)

Outputs:
  ipo_data/output/analysis_enriched.csv  (all rows; home_country fixed + flags)
  ipo_data/output/analysis_final.csv      (keep_main == True)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

import enrich_analysis as E

ROOT = Path(__file__).resolve().parent.parent          # project root (scripts/..)
ENRICHED = ROOT / "data" / "interim" / "analysis_enriched.csv"
FINAL = ROOT / "data" / "final" / "analysis_final.csv"


def main():
    df = pd.read_csv(ENRICHED, dtype={"cik": str})
    df["cik"] = df["cik"].str.zfill(10)

    # --- 1. re-extract home_country for foreign rows (shell guard) -----------
    foreign = df[df["foreign"] == 1]
    changed = recovered = now_missing = 0
    for i, r in foreign.iterrows():
        url = E.clean_field(r.get("filing_doc_url_initial"))
        try:
            h = E.field_home_country(r["cik"], 1, url)
        except Exception:
            continue
        old = r.get("home_country")
        new = h["home_country"]
        if (pd.isna(old) and new is not None) or (not pd.isna(old) and str(old) != str(new)):
            changed += 1
            if (pd.isna(old) or old in E.SHELL_JURISDICTIONS) and new and new not in E.SHELL_JURISDICTIONS:
                recovered += 1
            if not pd.isna(old) and old not in E.SHELL_JURISDICTIONS and new is None:
                now_missing += 1
        for k in ("home_country", "country_incorporation", "country_operations",
                  "country_mismatch_flag", "home_country_source"):
            df.at[i, k] = h[k]
    shells_left = int(df["home_country"].isin(E.SHELL_JURISDICTIONS).sum())
    print(f"home_country re-extract: {changed} changed | {recovered} recovered from shell/blank "
          f"| {now_missing} now MISSING | shells remaining: {shells_left}")

    # --- 2. exclusion flags --------------------------------------------------
    oh = pd.to_numeric(df["overhang_adj"], errors="coerce")
    op = pd.to_numeric(df["offer_price"], errors="coerce")
    gp = pd.to_numeric(df["gross_proceeds"], errors="coerce")

    df["data_error"] = (oh > 50).astype(int)
    df["micro_cap"] = ((op < 5) | (gp < 5e6)).astype(int)
    df["thin_float"] = (oh > 30).astype(int)

    df["exclude_reason"] = np.where(df["data_error"] == 1,
                                    "data_error: overhang>50 (share-count parse error)", "")
    df["keep_main"] = (df["data_error"] == 0).astype(int)

    df.to_csv(ENRICHED, index=False)
    final = df[df["keep_main"] == 1].copy()
    final.to_csv(FINAL, index=False)

    # --- 3. report -----------------------------------------------------------
    print(f"\nHARD EXCLUDED (keep_main=0): {int((df.keep_main == 0).sum())}")
    for _, r in df[df.keep_main == 0].iterrows():
        print(f"   - {r['company_name'][:34]:<34} {r['exclude_reason']}  (overhang={r['overhang_adj']:.0f})")

    print(f"\nFLAGGED but KEPT:")
    print(f"   micro_cap (offer<$5 or proceeds<$5m): {int(df.micro_cap.sum())} "
          f"(dom {int(df[(df.foreign==0)].micro_cap.sum())}, for {int(df[(df.foreign==1)].micro_cap.sum())})")
    print(f"   thin_float (overhang>30):             {int(df.thin_float.sum())}")

    print(f"\nROW COUNTS:  enriched(all) {len(df)}  ->  analysis_final {len(final)}")
    print(f"  final cohort split: dom {int((final.foreign==0).sum())}, for {int((final.foreign==1).sum())}")
    print(f"\nhome_country source breakdown (final):")
    print(final.home_country_source.value_counts().to_string())
    print(f"\nwrote {ENRICHED.name} (all rows + flags) and {FINAL.name} (keep_main)")


if __name__ == "__main__":
    main()
