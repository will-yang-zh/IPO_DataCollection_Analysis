"""Fill missing underwriter_rank in analysis_enriched.csv from Underwriter-Rank.xls.

Only touches rows where underwriter_rank is currently blank (MISSING/UNMATCHED).
Builds a name->Carter-Manaster-rank dict from the Loughran-Ritter file (most
recent period available, plus the '2014 ranks' boutique sheet), then re-scans
each row's cached 424B cover for any of those bank names; earliest match = lead.
Never overwrites an existing rank. Writes back in place + a fill report.
"""
from __future__ import annotations

import re
import math
import pandas as pd

import enrich_analysis as E   # reuse get_html / clean_field / html_text / caches + ROOT

CSV = E.ROOT / "data" / "interim" / "analysis_enriched.csv"
XLS = E.ROOT / "inputs" / "Underwriter-Rank.xls"

# recent-first rank columns in Sheet1; fall back through older periods
RANK_COLS = ["Rank26", "Rank25", "Rank24", "Rank23", "Rank2122", "Rank1820",
             "Rank1517", "Rank1214", "Rank1113", "Rank0912", "Rank0809"]
GENERIC = {"securities", "inc", "llc", "lp", "ltd", "plc", "co", "corp",
           "corporation", "company", "incorporated", "group", "the"}
# whole-core names too generic to match safely on (ordinary words that also
# appear in prospectus prose and would false-match a single bank token)
STOP_CORES = {"first", "national", "global", "capital", "markets", "partners",
              "financial", "investment", "bank", "america", "international",
              "digital", "liberty", "fortune", "summit", "pinnacle", "alliance",
              "industrial", "freedom", "sunrise", "network"}


def norm(name: str) -> str:
    s = re.sub(r"[^\w ]", " ", str(name).lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def core(name: str) -> str | None:
    """Normalised name with trailing generic tokens stripped (keep capital/group)."""
    toks = norm(name).split()
    while toks and toks[-1] in GENERIC:
        toks.pop()
    c = " ".join(toks)
    if len(c) < 4 or c in STOP_CORES:
        return None
    return c


def recent_rank(row, cols) -> int | None:
    for c in cols:
        if c not in row:
            continue
        v = row[c]
        if pd.isna(v):
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if f <= -9:                 # -9 = not in business that period
            continue
        return int(math.floor(f))   # 7.001 -> 7
    return None


def build_dict():
    d = {}
    s1 = pd.read_excel(XLS, sheet_name="Sheet1")
    namecol = s1.columns[0]
    cols = [c for c in RANK_COLS if c in s1.columns]
    for _, r in s1.iterrows():
        c = core(r[namecol])
        rk = recent_rank(r, cols)
        if c and rk is not None:
            d.setdefault(c, rk)
    # boutique sheet (2014 ranks) — fills small-cap underwriters absent above
    try:
        s2 = pd.read_excel(XLS, sheet_name="2014 ranks")
        ncol, rcol = s2.columns[0], s2.columns[1]
        for _, r in s2.iterrows():
            c = core(r[ncol])
            if not c or pd.isna(r[rcol]):
                continue
            try:
                rk = int(math.floor(float(r[rcol])))
            except (TypeError, ValueError):
                continue
            if rk > -9:
                d.setdefault(c, rk)
    except Exception as e:
        print("note: 2014 ranks sheet skipped:", e)
    return d


def main():
    bank_rank = build_dict()
    print(f"underwriter dict: {len(bank_rank):,} bank names with a rank")
    # one alternation regex, longest cores first so specific names win
    cores = sorted(bank_rank, key=len, reverse=True)
    big = re.compile(r"\b(" + "|".join(re.escape(c) for c in cores) + r")\b")

    df = pd.read_csv(CSV, dtype={"cik": str})
    df["cik"] = df["cik"].str.zfill(10)

    # Re-runnable: anything not matched by the hand lookup is fair game to (re)fill.
    fillable = df["underwriter_rank_source"].isin(["MISSING", "UNMATCHED", "ritter_xls"]) \
        | df["underwriter_rank"].isna()
    df.loc[fillable, ["underwriter_rank", "lead_underwriter_clean"]] = pd.NA
    df.loc[fillable, "underwriter_rank_source"] = "MISSING"
    todo = df[fillable]
    print(f"rows needing a rank: {len(todo)}")

    filled, examples = 0, []
    for i, row in todo.iterrows():
        url = E.clean_field(row.get("filing_doc_url_424b"))
        raw = E.get_html(row["cik"], url, E.B424_CACHE)
        if raw is None:
            continue
        full = norm(E.html_text(raw))
        # Underwriters are listed at the bottom of the cover, immediately before
        # "prospectus dated ...". Searching that syndicate block (not the whole
        # cover) avoids matching bank-like words in the body prose ("digital").
        mk = re.search(r"(the date of this prospectus|prospectus dated)", full[:25000])
        region = full[max(0, mk.start() - 3000):mk.start()] if mk else full[:12000]
        m = big.search(region)        # left-to-right; first hit = lead (top-left)
        if m:
            best = m.group(1)
            df.at[i, "underwriter_rank"] = float(bank_rank[best])
            df.at[i, "lead_underwriter_clean"] = best
            df.at[i, "underwriter_rank_source"] = "ritter_xls"
            filled += 1
            if len(examples) < 18:
                examples.append((row["company_name"][:34], best, bank_rank[best]))

    df.to_csv(CSV, index=False)
    print(f"\nfilled {filled} of {len(todo)} missing rows -> {CSV}")
    print("now filled overall:", int(df["underwriter_rank"].notna().sum()), "/", len(df))
    print("by source:\n" + df["underwriter_rank_source"].value_counts().to_string())
    print("\nsample fills (company -> matched bank, rank):")
    for nm, b, rk in examples:
        print(f"  {nm:<34} -> {b}  (rank {rk})")


if __name__ == "__main__":
    main()
