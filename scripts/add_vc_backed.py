"""Add vc_backed to the final analysis files, merged from the Ritter VC column.

Cohort A (domestic) seeds carry a seed_key of the form
    A_domestic|{ticker}|{ritter_name}|{offer_date}
constructed in ipo_pipeline/run.py. That key reconstructs from the Ritter
IPO-age workbook with a 100% match, so vc_backed is merged exactly on seed_key.

Coding (Ritter 'VC' column: 0=not VC, 1=VC-backed, 2=other/buyout-type,
9 & '.' = missing):
    vc_backed = 1   if VC == 1
              = 0   if VC in {0, 2}      (VC==2 = non-VC backing; flip here if
                                          you want buyout counted as VC-backed)
              = NaN if VC in {9, '.'} or unmatched
Foreign (Cohort B / foreign==1) issuers have no Ritter row -> vc_backed = NaN
(source 'foreign_na'). So vc_backed is a domestic-coverage control, like
underwriter_rank: use it in a domestic-subsample or M4-style robustness spec,
not the full-coverage core (it would drop every foreign row).

Run AFTER clean_analysis (operates on the final files the models read):
    python scripts/add_vc_backed.py
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RITTER = ROOT / "inputs" / "IPO-age.xlsx"
TARGETS = [ROOT / "data" / "final" / "analysis_clean.csv",
           ROOT / "data" / "final" / "analysis_zero_clean.csv"]


def vc_lookup() -> dict[str, float]:
    """seed_key -> vc_backed (1/0/NaN) for every domestic Ritter IPO."""
    r = pd.read_excel(RITTER, sheet_name="1975-2025")
    r["dt"] = pd.to_datetime(r["offer date"].astype(str), format="%Y%m%d", errors="coerce")
    r = r[(r["ADR (2=ADR)"] == 1) & r["dt"].notna()].copy()

    def code(v):
        try:
            iv = int(v)
        except (ValueError, TypeError):
            return pd.NA
        return 1 if iv == 1 else (0 if iv in (0, 2) else pd.NA)

    def key(row):
        tic = str(row["Ticker"]).strip().upper() if pd.notna(row["Ticker"]) else "None"
        return f"A_domestic|{tic}|{str(row['IPO name']).strip()}|{row['dt'].date()}"

    return {key(row): code(row["VC"]) for _, row in r.iterrows()}


def add_to(path: Path, look: dict) -> None:
    if not path.exists():
        print(f"  SKIP (missing): {path.name}")
        return
    df = pd.read_csv(path, low_memory=False)
    if "seed_key" not in df.columns:
        print(f"  SKIP ({path.name}): no seed_key column")
        return

    is_foreign = df["foreign"].astype("Int64") == 1
    vc = df["seed_key"].map(look)                      # NaN for foreign / unmatched
    src = pd.Series("MISSING", index=df.index)
    src[is_foreign] = "foreign_na"
    src[~is_foreign & df["seed_key"].isin(look)] = "ritter"
    df["vc_backed"] = vc
    df["vc_backed_source"] = src
    df.to_csv(path, index=False)

    dom = df[~is_foreign]
    print(f"  {path.name}: n={len(df)}  domestic={len(dom)}")
    print(f"     vc_backed=1: {(dom['vc_backed'] == 1).sum()}  "
          f"=0: {(dom['vc_backed'] == 0).sum()}  "
          f"NaN(dom): {dom['vc_backed'].isna().sum()}  | foreign NaN: {int(is_foreign.sum())}")


def main():
    look = vc_lookup()
    print(f"Ritter domestic VC lookup: {len(look)} seed_keys "
          f"({sum(v == 1 for v in look.values())} VC-backed)")
    for t in TARGETS:
        add_to(t, look)


if __name__ == "__main__":
    main()
