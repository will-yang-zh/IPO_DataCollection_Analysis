"""Quality-control scan of analysis_enriched.csv.

Re-derives and cross-checks every field against (a) its own definitional
formula, (b) plausible domain ranges, (c) its _source flag, (d) the winsorise/
z-score transforms, and (e) the ORIGINAL cached sources (EDGAR submissions
JSON, risk_text/*.md headers, risk_tone.csv). Cache-only: no network.

Severities:
  FAIL  - data is definitionally wrong / impossible / internally contradictory
  WARN  - implausible or worth a human glance, not necessarily wrong
  INFO  - coverage / missingness, no judgement

Outputs:
  console summary (checks x severity, with examples)
  qc_issues.csv   - one row per flagged cell: check, severity, cik, company, detail
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import enrich_analysis as E          # TECH_SIC, pipeline_cached, SUB_CACHE
from make_analysis import WINSOR_VARS, ZSCORE_VARS, WINSOR_P

ROOT = Path(__file__).resolve().parent.parent          # project root (scripts/..)
CSV = ROOT / "data" / "interim" / "analysis_enriched.csv"
RISK_DIR = ROOT / "risk_text"
TONE_CSV = ROOT / "data" / "interim" / "risk_tone.csv"
ISSUES = ROOT / "reports" / "qc_issues.csv"
SHELL = {"Cayman Islands", "British Virgin Islands", "Bermuda"}

issues: list[dict] = []


def flag(check, severity, df_or_mask, detail, base=None):
    """Record flagged rows. df_or_mask: a boolean Series over `base` (or a DataFrame)."""
    if base is None:
        base = DF
    if isinstance(df_or_mask, pd.Series) and df_or_mask.dtype == bool:
        sub = base[df_or_mask]
    else:
        sub = df_or_mask
    for _, r in sub.iterrows():
        d = detail(r) if callable(detail) else detail
        issues.append({"check": check, "severity": severity,
                       "cik": r.get("cik"), "company": str(r.get("company_name"))[:36],
                       "detail": d})


def num(s):
    return pd.to_numeric(DF[s], errors="coerce") if s in DF.columns else pd.Series(np.nan, index=DF.index)


# ---------------------------------------------------------------------------
DF = pd.read_csv(CSV, dtype={"cik": str})
N = len(DF)
print(f"QC scan of {CSV.name}: {N} rows, {DF.shape[1]} columns\n")


# === A. structure ==========================================================
def check_structure():
    bad = ~DF["cik"].fillna("").str.match(r"^\d{10}$")
    flag("A1_cik_format", "FAIL", bad, lambda r: f"cik={r['cik']!r}")
    dupes = DF["cik"][DF["cik"].duplicated(keep=False)]
    if len(dupes):
        flag("A2_cik_unique", "FAIL", DF[DF["cik"].isin(dupes)], "duplicate cik")
    req = ["underpricing", "offer_price", "first_day_close", "foreign", "cohort",
           "ipo_year", "tech_dummy", "firm_age", "underwriter_rank", "home_country"]
    miss = [c for c in req if c not in DF.columns]
    if miss:
        issues.append({"check": "A3_required_cols", "severity": "FAIL",
                       "cik": "-", "company": "-", "detail": f"missing cols: {miss}"})


# === B. definitional formulas ==============================================
def _mismatch(a, b, rtol=1e-4, atol=1e-6):
    both = a.notna() & b.notna()
    close = np.isclose(a.where(both), b.where(both), rtol=rtol, atol=atol)
    return both & ~pd.Series(close, index=a.index)


def check_formulas():
    op, cl, up = num("offer_price"), num("first_day_close"), num("underpricing")
    recompute_up = (cl - op) / op
    bad = _mismatch(up, recompute_up, rtol=1e-3)
    flag("B1_underpricing_formula", "FAIL", bad,
         lambda r: f"stored={r['underpricing']} vs (close-offer)/offer="
                   f"{(float(r['first_day_close'])-float(r['offer_price']))/float(r['offer_price']):.4f}")

    for col, src in [("ln_proceeds", "gross_proceeds"),
                     ("ln_rf_words", "rf_word_count"),
                     ("ln_market_cap", "market_cap_offer")]:
        if col in DF.columns and src in DF.columns:
            bad = _mismatch(num(col), np.log(num(src)), rtol=1e-4)
            flag(f"B2_{col}_log", "FAIL", bad, lambda r, c=col, s=src: f"{c}={r.get(c)} vs ln({s})")

    # foreign <-> cohort
    fc = ((DF["foreign"] == 1) != (DF["cohort"] == "B_foreign"))
    flag("B3_foreign_cohort", "FAIL", fc, lambda r: f"foreign={r['foreign']} cohort={r['cohort']}")

    # firm_age == ipo_year - founding_year
    if {"firm_age", "founding_year", "ipo_year"} <= set(DF.columns):
        fa, fy, iy = num("firm_age"), num("founding_year"), num("ipo_year")
        bad = _mismatch(fa, iy - fy, atol=0.5)
        flag("B4_firm_age_formula", "FAIL", bad,
             lambda r: f"age={r['firm_age']} ipo_year={r['ipo_year']} found={r['founding_year']}")

    # tech_dummy re-derived from sic_code
    if {"tech_dummy", "sic_code"} <= set(DF.columns):
        def redo(v):
            try:
                return int(int(float(v)) in E.TECH_SIC)
            except (TypeError, ValueError):
                return np.nan
        rederived = DF["sic_code"].map(redo)
        td = num("tech_dummy")
        bad = (td.notna() & rederived.notna() & (td != rederived))
        flag("B5_tech_dummy_sic", "FAIL", bad,
             lambda r: f"tech={r['tech_dummy']} sic={r['sic_code']}")

    # net tone == positive - negative ; pct == n / n_lm
    if {"lm_net_tone", "lm_positive_pct", "lm_negative_pct"} <= set(DF.columns):
        bad = _mismatch(num("lm_net_tone"), num("lm_positive_pct") - num("lm_negative_pct"), atol=1e-6)
        flag("B6_net_tone_formula", "FAIL", bad, "net_tone != positive_pct - negative_pct")
    if {"n_lm", "lm_negative_n", "lm_negative_pct"} <= set(DF.columns):
        bad = _mismatch(num("lm_negative_pct"), num("lm_negative_n") / num("n_lm"), atol=1e-6)
        flag("B7_tone_pct_formula", "FAIL", bad, "lm_negative_pct != n/n_lm")


# === C. domain / plausibility ==============================================
def check_domains():
    op, cl, up = num("offer_price"), num("first_day_close"), num("underpricing")
    flag("C1_offer_price_pos", "FAIL", (up.notna() & ~(op > 0)),
         lambda r: f"offer_price={r['offer_price']}")
    flag("C2_close_nonneg", "FAIL", (cl.notna() & (cl < 0)), lambda r: f"close={r['first_day_close']}")

    uw = num("underwriter_rank")
    flag("C3_uw_rank_range", "FAIL", (uw.notna() & ~uw.between(0, 9)),
         lambda r: f"rank={r['underwriter_rank']}")

    if {"firm_age", "founding_year", "ipo_year"} <= set(DF.columns):
        fa, fy, iy = num("firm_age"), num("founding_year"), num("ipo_year")
        flag("C4_firm_age_bounds", "FAIL",
             (fy.notna() & (~fy.between(1850, iy))), lambda r: f"founding={r['founding_year']} ipo={r['ipo_year']}")
        flag("C4b_firm_age_neg", "FAIL", (fa.notna() & (fa < 0)), lambda r: f"age={r['firm_age']}")

    iy = num("ipo_year")
    flag("C5_ipo_year_window", "WARN", (iy.notna() & ~iy.between(2019, 2025)),
         lambda r: f"ipo_year={r['ipo_year']}")

    for c in [c for c in DF.columns if re.match(r"lm_\w+_pct$", c)]:
        v = num(c)
        flag(f"C6_tone_range[{c}]", "WARN", (v.notna() & ~v.between(-0.05, 0.30)),
             lambda r, c=c: f"{c}={r[c]}")

    oh = num("overhang_adj")
    flag("C7_overhang_neg", "WARN", (oh.notna() & (oh < 0)), lambda r: f"overhang_adj={r['overhang_adj']}")
    flag("C7b_overhang_extreme", "WARN", (oh.notna() & (oh > 50)), lambda r: f"overhang_adj={r['overhang_adj']:.1f}")

    flag("C8_underpricing_extreme", "WARN", (up.notna() & ((up < -0.95) | (up > 8))),
         lambda r: f"underpricing={r['underpricing']:.2f}")

    for c in ["foreign", "tech_dummy", "is_spac", "is_unit", "country_mismatch_flag"]:
        if c in DF.columns:
            v = num(c)
            flag(f"C9_binary[{c}]", "FAIL", (v.notna() & ~v.isin([0, 1])), lambda r, c=c: f"{c}={r[c]}")


# === D. source-flag logic ==================================================
def check_sources():
    pairs = [("underwriter_rank", "underwriter_rank_source",
              {"lookup_table", "ritter_xls"}, {"MISSING", "UNMATCHED"}),
             ("firm_age", "firm_age_source", None, {"MISSING"}),
             ("tech_dummy", "tech_dummy_source", {"edgar_sic"}, {"MISSING"})]
    for val, src, ok_filled, ok_blank in pairs:
        if val not in DF.columns or src not in DF.columns:
            continue
        v = num(val)
        filled_bad = v.notna() & DF[src].isin(ok_blank)
        flag(f"D1_{val}_filled_but_missingflag", "FAIL", filled_bad,
             lambda r, s=src: f"value present but source={r[s]}")
        if ok_filled is not None:
            blank_bad = v.isna() & DF[src].isin(ok_filled)
            flag(f"D2_{val}_blank_but_filledflag", "FAIL", blank_bad,
                 lambda r, s=src: f"value blank but source={r[s]}")

    # home_country logic
    if {"home_country", "home_country_source", "foreign"} <= set(DF.columns):
        dom_bad = (DF["foreign"] == 0) & (DF["home_country"] != "US")
        flag("D3_domestic_home", "FAIL", dom_bad, lambda r: f"domestic but home={r['home_country']}")
        src_bad = (DF["foreign"] == 0) & (DF["home_country_source"] != "domestic_default")
        flag("D3b_domestic_source", "FAIL", src_bad, lambda r: f"domestic source={r['home_country_source']}")
        shell_bad = DF["home_country"].isin(SHELL)
        flag("D4_home_is_shell", "WARN", shell_bad,
             lambda r: f"home={r['home_country']} (tax shell; ops likely mis-parsed)")
        mism = num("country_mismatch_flag")
        inc, ops = DF.get("country_incorporation"), DF.get("country_operations")
        if inc is not None and ops is not None:
            expect = (inc.notna() & ops.notna() & (inc != ops)).astype(float)
            bad = mism.notna() & (mism != expect)
            flag("D5_mismatch_flag_consistency", "WARN", bad,
                 lambda r: f"flag={r['country_mismatch_flag']} inc={r.get('country_incorporation')} ops={r.get('country_operations')}")


# === E. winsorise / z-score integrity =====================================
def check_transforms():
    lo, hi = WINSOR_P
    for v in WINSOR_VARS:
        w = f"{v}_w"
        if v not in DF.columns or w not in DF.columns:
            continue
        raw = num(v)
        ql, qh = raw.quantile(lo), raw.quantile(hi)
        expect = raw.clip(ql, qh)
        bad = _mismatch(num(w), expect, rtol=1e-5, atol=1e-8)
        flag(f"E1_winsor[{v}]", "FAIL", bad, lambda r, w=w: f"{w}={r[w]} outside [{ql:.4g},{qh:.4g}]"
             if False else f"{w} != clip(raw,1%,99%)")
    for v in ZSCORE_VARS:
        z, w = f"{v}_z", f"{v}_w"
        if z not in DF.columns or w not in DF.columns:
            continue
        s = num(w)
        expect = (s - s.mean()) / s.std(ddof=0)
        bad = _mismatch(num(z), expect, rtol=1e-4, atol=1e-6)
        flag(f"E2_zscore[{v}]", "FAIL", bad, lambda r, z=z: f"{z} != (w-mean)/sd")
        zz = num(z)
        if zz.notna().sum() and (abs(zz.mean()) > 1e-6 or abs(zz.std(ddof=0) - 1) > 1e-6):
            issues.append({"check": f"E3_zstats[{v}]", "severity": "WARN", "cik": "-",
                           "company": "-", "detail": f"mean={zz.mean():.2e} sd={zz.std(ddof=0):.4f}"})


# === F. cross-check against ORIGINAL cached sources ========================
def _cached_submissions(cik):
    cp = E.SUB_CACHE / f"{cik}.json"
    raw = cp.read_bytes() if cp.exists() else \
        E.pipeline_cached(f"https://data.sec.gov/submissions/CIK{cik}.json")
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def check_cache_crosscheck():
    sic_miss = sic_mismatch = 0
    for _, r in DF.iterrows():
        sub = _cached_submissions(r["cik"])
        if sub is None:
            sic_miss += 1
            continue
        cache_sic = str(sub.get("sic") or "").strip()
        stored = str(r.get("sic_code") or "").strip()
        try:
            same = stored and cache_sic and int(float(stored)) == int(cache_sic)
        except ValueError:
            same = (stored == cache_sic)
        if stored and cache_sic and not same:
            sic_mismatch += 1
            issues.append({"check": "F1_sic_vs_cache", "severity": "FAIL", "cik": r["cik"],
                           "company": str(r["company_name"])[:36],
                           "detail": f"stored sic={stored} vs cache sic={cache_sic}"})
    issues.append({"check": "F1_sic_cache_coverage", "severity": "INFO", "cik": "-", "company": "-",
                   "detail": f"submissions cache hit {N - sic_miss}/{N}; sic mismatches {sic_mismatch}"})

    # rf_word_count vs risk_text/*.md header
    if "rf_word_count" in DF.columns:
        no_file = wc_mismatch = 0
        for _, r in DF.iterrows():
            if pd.isna(r["rf_word_count"]):
                continue
            p = RISK_DIR / f"{r['cik']}.md"
            if not p.exists():
                no_file += 1
                issues.append({"check": "F2_rf_no_file", "severity": "FAIL", "cik": r["cik"],
                               "company": str(r["company_name"])[:36],
                               "detail": "rf_word_count present but no risk_text/*.md"})
                continue
            m = re.search(r"word_count: (\d+)", p.read_text(encoding="utf-8", errors="replace")[:600])
            if m and int(m.group(1)) != int(r["rf_word_count"]):
                wc_mismatch += 1
                issues.append({"check": "F2_rf_wordcount", "severity": "FAIL", "cik": r["cik"],
                               "company": str(r["company_name"])[:36],
                               "detail": f"csv={int(r['rf_word_count'])} vs md header={m.group(1)}"})
        issues.append({"check": "F2_rf_text_summary", "severity": "INFO", "cik": "-", "company": "-",
                       "detail": f"rf rows missing md file {no_file}; wordcount mismatches {wc_mismatch}"})

    # tone vs risk_tone.csv (the scoring source of truth)
    if TONE_CSV.exists() and "lm_negative_pct" in DF.columns:
        tone = pd.read_csv(TONE_CSV, dtype={"cik": str}).set_index("cik")
        nmis = 0
        for _, r in DF.iterrows():
            if pd.isna(r["lm_negative_pct"]) or r["cik"] not in tone.index:
                continue
            if not np.isclose(float(r["lm_negative_pct"]), float(tone.at[r["cik"], "lm_negative_pct"]),
                              rtol=1e-6, atol=1e-9):
                nmis += 1
        issues.append({"check": "F3_tone_vs_source", "severity": "FAIL" if nmis else "INFO",
                       "cik": "-", "company": "-", "detail": f"tone mismatches vs risk_tone.csv: {nmis}"})


# === G. coverage (INFO) ====================================================
def check_coverage():
    for f in ["tech_dummy", "firm_age", "underwriter_rank", "home_country"]:
        if f not in DF.columns:
            continue
        filled = DF[f].notna().sum()
        dom = DF[(DF.foreign == 0)][f].notna().sum()
        forn = DF[(DF.foreign == 1)][f].notna().sum()
        nd = (DF.foreign == 0).sum(); nf = (DF.foreign == 1).sum()
        issues.append({"check": f"G_coverage[{f}]", "severity": "INFO", "cik": "-", "company": "-",
                       "detail": f"all {filled}/{N} ({100*filled/N:.0f}%); dom {dom}/{nd}; for {forn}/{nf}"})


def main():
    for fn in (check_structure, check_formulas, check_domains, check_sources,
               check_transforms, check_cache_crosscheck, check_coverage):
        try:
            fn()
        except Exception as e:
            issues.append({"check": fn.__name__, "severity": "FAIL", "cik": "-",
                           "company": "-", "detail": f"QC check crashed: {e}"})

    rep = pd.DataFrame(issues)
    rep.to_csv(ISSUES, index=False)

    # console summary
    print("=== QC SUMMARY (checks grouped) ===")
    for sev in ("FAIL", "WARN", "INFO"):
        s = rep[rep.severity == sev]
        if s.empty:
            continue
        print(f"\n[{sev}]")
        for chk, g in s.groupby("check"):
            ex = g.iloc[0]["detail"]
            row_chks = g[g.cik != "-"]
            n = len(row_chks) if len(row_chks) else ""
            cnt = f"{n} rows" if n else g.iloc[0]["detail"]
            print(f"  {chk:<34} {cnt if n else ''}" + ("" if n else f"  {ex}"))
            if n and n <= 6:
                for _, r in row_chks.iterrows():
                    print(f"        - {r['cik']} {r['company']}: {r['detail']}")

    n_fail = (rep.severity == "FAIL").sum()
    n_fail_rows = rep[(rep.severity == "FAIL") & (rep.cik != "-")].shape[0]
    n_warn = rep[(rep.severity == "WARN") & (rep.cik != "-")].shape[0]
    print("\n" + "=" * 60)
    print(f"VERDICT: {'PASS - no correctness failures' if n_fail == 0 else f'{n_fail} FAIL checks ({n_fail_rows} rows)'}"
          f" | {n_warn} WARN rows for review")
    print(f"full triage -> {ISSUES}")


if __name__ == "__main__":
    main()
