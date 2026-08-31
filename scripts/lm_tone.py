"""Loughran-McDonald tone measures for the Risk Factors corpus.

Reads risk_text/{cik}.md, tokenizes per the LM convention (alphabetic tokens,
uppercased, counted only if present in the LM Master Dictionary), and scores
each document on the LM categories. SHORT-flagged extractions are skipped
(treated as missing text downstream, consistent with make_analysis.py).

Denominator convention: proportions use n_lm (tokens found in the Master
Dictionary), the convention of LM's own 10-X parsing code; the raw alphabetic
token count is kept alongside for reference.

Input : lm_dict.csv  (Loughran-McDonald_MasterDictionary_1993-2025, SRaF)
Output: ipo_data/output/risk_tone.csv, one row per CIK
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # project root (scripts/..)
DICT_CSV = ROOT / "inputs" / "lm_dict.csv"
RISK_DIR = ROOT / "risk_text"
OUT = ROOT / "data" / "interim" / "risk_tone.csv"

CATEGORIES = ["Negative", "Positive", "Uncertainty", "Litigious",
              "Strong_Modal", "Weak_Modal", "Constraining"]

TOKEN_RE = re.compile(r"[A-Za-z]+")
HEADER_RE = re.compile(r"^---\n.*?\n---\n", re.S)


def load_dictionary():
    master = set()
    cats = {c: set() for c in CATEGORIES}
    with open(DICT_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            w = row["Word"].upper()
            master.add(w)
            for c in CATEGORIES:
                # nonzero value = year the word entered the category
                if row[c].strip() not in ("0", ""):
                    cats[c].add(w)
    return master, cats


def main():
    master, cats = load_dictionary()
    print(f"dictionary: {len(master):,} words | " +
          ", ".join(f"{c} {len(cats[c]):,}" for c in CATEGORIES))

    rows = []
    files = sorted(RISK_DIR.glob("*.md"))
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        head = text[:600]
        if "short_flag: true" in head:
            continue                      # parse-anomaly texts -> missing, not scored
        body = HEADER_RE.sub("", text, count=1)
        tokens = [t.upper() for t in TOKEN_RE.findall(body)]
        in_lm = [t for t in tokens if t in master]
        n_lm = len(in_lm)
        if n_lm == 0:
            continue
        r = {"cik": p.stem, "n_tokens": len(tokens), "n_lm": n_lm}
        for c in CATEGORIES:
            cnt = sum(1 for t in in_lm if t in cats[c])
            r[f"lm_{c.lower()}_n"] = cnt
            r[f"lm_{c.lower()}_pct"] = cnt / n_lm
        r["lm_net_tone"] = (r["lm_positive_n"] - r["lm_negative_n"]) / n_lm
        rows.append(r)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"scored {len(rows)} documents -> {OUT}")

    # quick distribution check
    import statistics as st
    for c in ("negative", "uncertainty", "positive"):
        v = sorted(r[f"lm_{c}_pct"] for r in rows)
        print(f"  lm_{c}_pct: median {st.median(v):.4f} "
              f"p10 {v[len(v)//10]:.4f} p90 {v[9*len(v)//10]:.4f}")


if __name__ == "__main__":
    main()
