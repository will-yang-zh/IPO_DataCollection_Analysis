"""Enrich analysis.csv with tech_dummy, firm_age, underwriter_rank, home_country.

Every added field carries a *_source flag. Missing values are flagged, never
fatal -- every network call and parse is wrapped so one failure flags the cell
and the run continues. Caches everything; re-runs skip completed fetches.

Sources, in cache-priority order (so a re-scrape costs ~no network):
  - submissions JSON : cache/submissions/{cik}.json -> ipo_pipeline sha1 cache -> network
  - initial filing   : raw_html/{cik}.html -> cache/filings/{cik}.html -> sha1 cache -> network
  - 424B cover       : cache/filings_424b/{cik}.html -> sha1 cache -> network

Usage (from E:\\Dissertation, AppData CPython):
  python enrich_analysis.py --limit 10     # test
  python enrich_analysis.py                # full run

Outputs:
  ipo_data/output/analysis_enriched.csv
  enrichment_coverage.csv  (+ console coverage report)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

# --- config ------------------------------------------------------------------
CONTACT = "William Yang research wzy@example.com"   # placeholder, replace me
HEADERS = {"User-Agent": CONTACT, "Accept-Encoding": "gzip, deflate"}
MIN_INTERVAL = 1.0 / 8.0                             # SEC: <=8 req/sec

ROOT = Path(__file__).resolve().parent.parent          # project root (scripts/..)
SRC = ROOT / "data" / "interim" / "analysis.csv"
OUT = ROOT / "data" / "interim" / "analysis_enriched.csv"
COVERAGE = ROOT / "reports" / "enrichment_coverage.csv"

PIPELINE_HTTP_CACHE = ROOT / "ipo_data" / "cache" / "http"   # sha1(url).cache
RAW_HTML = ROOT / "raw_html"                                 # initial filings
SUB_CACHE = ROOT / "cache" / "submissions"
FILING_CACHE = ROOT / "cache" / "filings"
B424_CACHE = ROOT / "cache" / "filings_424b"

# --- SIC high-tech (Loughran-Ritter) ----------------------------------------
def _tech_set():
    s = set()
    for a, b in [(3571, 3577), (3661, 3674), (3825, 3827), (7371, 7379)]:
        s.update(range(a, b + 1))
    s.update([3812, 3823, 4899, 3559, 3674])
    return s
TECH_SIC = _tech_set()

# --- Carter-Manaster lead-underwriter ranks ---------------------------------
# key = normalised bank name -> CM rank (0-9). Matched as token-flexible regex.
UW_RANKS = {
    "goldman sachs": 9.0, "morgan stanley": 9.0, "jp morgan": 9.0,
    "jpmorgan": 9.0, "bank of america": 9.0, "bofa": 9.0, "merrill lynch": 9.0,
    "citigroup": 9.0, "citi": 9.0, "credit suisse": 9.0, "barclays": 9.0,
    "deutsche bank": 9.0, "wells fargo": 9.0, "ubs": 9.0,
    "jefferies": 8.0, "evercore": 8.0, "william blair": 8.0, "rbc capital": 8.0,
    "rbc": 8.0, "allen": 8.0,
    "cowen": 7.0, "piper sandler": 7.0, "piper jaffray": 7.0,
    "raymond james": 7.0, "stifel": 7.0, "kbw": 7.0, "truist": 7.0,
    "suntrust robinson": 7.0, "suntrust": 7.0,
    "needham": 6.0, "canaccord": 6.0, "oppenheimer": 6.0,
}

# --- country lexicon for home_country ---------------------------------------
COUNTRIES = [
    "Cayman Islands", "British Virgin Islands", "Bermuda", "Hong Kong",
    "China", "People's Republic of China", "Singapore", "Israel", "Japan",
    "South Korea", "Korea", "Taiwan", "United Kingdom", "England", "Ireland",
    "Germany", "France", "Netherlands", "Switzerland", "Sweden", "Luxembourg",
    "Brazil", "Mexico", "Argentina", "Canada", "Australia", "India",
    "Indonesia", "Malaysia", "Philippines", "Vietnam", "Thailand",
    "United Arab Emirates", "Greece", "Italy", "Spain", "Norway", "Denmark",
    "Finland", "Belgium", "Austria", "South Africa", "New Zealand", "Chile",
    "Cyprus",
    # NOTE: "Jersey"/"Guernsey" deliberately excluded -- "Jersey" collides with
    # US "New Jersey" (operations of US-listed biotechs), and both are offshore
    # financial centres rarely a true operating home; left to MISSING for review.
]
CITY_TO_COUNTRY = {
    "beijing": "China", "shanghai": "China", "shenzhen": "China",
    "hangzhou": "China", "guangzhou": "China", "nanjing": "China",
    "chengdu": "China", "wuhan": "China", "suzhou": "China", "xiamen": "China",
    "tel aviv": "Israel", "herzliya": "Israel", "jerusalem": "Israel",
    "singapore": "Singapore", "hong kong": "Hong Kong", "tokyo": "Japan",
    "seoul": "South Korea", "taipei": "Taiwan", "london": "United Kingdom",
    "sao paulo": "Brazil", "são paulo": "Brazil", "toronto": "Canada",
    "vancouver": "Canada", "montreal": "Canada", "sydney": "Australia",
    "mumbai": "India", "bangalore": "India", "bengaluru": "India",
    "dublin": "Ireland", "amsterdam": "Netherlands", "paris": "France",
}

_last_req = 0.0


def _throttle():
    global _last_req
    w = MIN_INTERVAL - (time.monotonic() - _last_req)
    if w > 0:
        time.sleep(w)
    _last_req = time.monotonic()


def fetch(url: str) -> bytes | None:
    for attempt in (1, 2, 3):
        try:
            _throttle()
            r = requests.get(url, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
            time.sleep(2 * attempt)
        except requests.RequestException:
            time.sleep(2 * attempt)
    return None


def pipeline_cached(url: str) -> bytes | None:
    p = PIPELINE_HTTP_CACHE / (hashlib.sha1(url.encode("utf-8")).hexdigest() + ".cache")
    return p.read_bytes() if p.exists() else None


def clean_field(v):
    s = str(v).strip()
    return s if s and s.lower() not in ("nan", "none") else None


def get_submissions(cik: str) -> dict | None:
    cp = SUB_CACHE / f"{cik}.json"
    if cp.exists():
        try:
            return json.loads(cp.read_text(encoding="utf-8"))
        except Exception:
            pass
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    raw = pipeline_cached(url) or fetch(url)
    if raw is None:
        return None
    try:
        cp.write_bytes(raw)
        return json.loads(raw)
    except Exception:
        return None


def get_html(cik: str, url: str | None, cache: Path,
             prefer_raw: bool = False) -> bytes | None:
    if prefer_raw:
        rp = RAW_HTML / f"{cik}.html"
        if rp.exists():
            return rp.read_bytes()
    cp = cache / f"{cik}.html"
    if cp.exists():
        return cp.read_bytes()
    if not url:
        return None
    raw = pipeline_cached(url) or fetch(url)
    if raw is None:
        return None
    try:
        cp.write_bytes(raw)
    except Exception:
        pass
    return raw


def html_text(raw: bytes) -> str:
    soup = BeautifulSoup(raw, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    txt = soup.get_text(" ")
    return re.sub(r"\s+", " ", txt)


# --- FIELD 1: tech_dummy ----------------------------------------------------
def field_tech(cik):
    sub = get_submissions(cik)
    if not sub:
        return {"sic_code": None, "tech_dummy": None, "tech_dummy_source": "MISSING"}
    sic = clean_field(sub.get("sic"))
    if not sic:
        return {"sic_code": None, "tech_dummy": None, "tech_dummy_source": "MISSING"}
    try:
        tech = int(int(sic) in TECH_SIC)
    except ValueError:
        return {"sic_code": sic, "tech_dummy": None, "tech_dummy_source": "MISSING"}
    return {"sic_code": sic, "tech_dummy": tech, "tech_dummy_source": "edgar_sic"}


# --- FIELD 2: firm_age ------------------------------------------------------
# Tiered, subject-anchored extraction. The earlier spec patterns matched the
# first "founded in YYYY" anywhere, which grabbed executives' OTHER companies
# ("he founded Grain Management in 2006") and subsidiaries ("CTI, founded in
# 1999"). We now require the issuer as the grammatical subject (we / the company
# / the registrant), prefer operating-founding verbs over legal-entity verbs
# (so VIE holdco incorporation years don't understate age), and only fall back
# to the original whole-document patterns if nothing subject-anchored is found.
_SUBJ = r"(?:we|our company|the company|the registrant|the issuer)"
_YR = r"((?:18|19|20)\d{2})"
_GAP = r"[^.]{0,45}?"
_OP_VERBS = r"(?:founded|established|commenced(?:\s+(?:our|its))?\s+operations|began\s+operations|started\s+operations)"
_LEGAL_VERBS = r"(?:incorporated|organized|formed|reincorporated)"

# tier -> compiled pattern (lower tier = higher confidence)
_AGE_TIERS = [
    ("prospectus_subject_op",
     re.compile(rf"\b{_SUBJ}\b{_GAP}\b{_OP_VERBS}\b\s+(?:in|during)\s+(?:[A-Za-z]+\s+)?{_YR}", re.I)),
    ("prospectus_subject_legal",
     re.compile(rf"\b{_SUBJ}\b{_GAP}\b{_LEGAL_VERBS}\b\s+(?:in|during)\s+(?:[A-Za-z]+\s+)?{_YR}", re.I)),
]
_AGE_WINDOW_HEAD = re.compile(
    r"(corporate (?:information|history)|our company|company overview|our history|overview of (?:our|the) (?:company|business))",
    re.I)
# original spec patterns, used only as last-resort fallback on the whole text
_AGE_FALLBACK = [
    re.compile(r"(?:founded|incorporated|established|organized|formed)\s+in\s+(\d{4})", re.I),
    re.compile(r"(?:founded|incorporated|established)\s+.{0,40}?\b(19\d{2}|20\d{2})\b", re.I),
    re.compile(r"(?:inception|commenced operations)\s+.{0,30}?\b(19\d{2}|20\d{2})\b", re.I),
]
# fallback guard: reject founding years that belong to a PERSON or to another
# company in a bio ("which he founded in 2006", "prior to founding X in 2002").
_NEG_CTX = re.compile(r"\b(he|she|who|whom|mr|ms|mrs|dr|prior to|co-?founded|founder|founding|served|joined)\b", re.I)
_NAME_DROP = {"inc", "corp", "corporation", "ltd", "limited", "llc", "plc", "sa",
              "ag", "nv", "co", "the", "incorporated", "company", "holdings",
              "holding", "group", "international", "technologies", "technology"}


def _name_core(company_name):
    """Distinctive leading tokens of the issuer name, as a \\W+-joined regex."""
    if not company_name:
        return None
    s = re.sub(r"[^\w ]", " ", str(company_name).lower())
    toks = [t for t in s.split() if t not in _NAME_DROP][:3]
    if not toks or (len(toks) == 1 and len(toks[0]) < 4):
        return None
    return r"\W+".join(map(re.escape, toks))


def _earliest_bound(pat, text, iy):
    """Earliest in-bound year matched by pat, with its sentence. (yr, sentence) or None."""
    best = None
    for m in pat.finditer(text):
        yr = int(m.group(1))
        if 1850 <= yr <= iy and (best is None or yr < best[0]):
            best = (yr, text[max(0, m.start() - 30):m.end() + 30])
    return best


def field_firm_age(cik, url, ipo_year, company_name=None):
    raw = get_html(cik, url, FILING_CACHE, prefer_raw=True)
    out = {"founding_year": None, "firm_age": None,
           "firm_age_source": "MISSING", "_firm_age_sentence": ""}
    if raw is None or pd.isna(ipo_year):
        return out
    text = html_text(raw)
    iy = int(ipo_year)

    def take(yr, sent, src):
        out.update(founding_year=yr, firm_age=iy - yr,
                   firm_age_source=src, _firm_age_sentence=sent.strip())

    # Tier 1-2: subject-anchored ("we"/"the company"), earliest in-bound year
    for src, pat in _AGE_TIERS:
        hit = _earliest_bound(pat, text, iy)
        if hit:
            take(hit[0], hit[1], src)
            return out
    # Tier 3: issuer-name-anchored ("New Fortress Energy ... was formed in 2014")
    core = _name_core(company_name)
    if core:
        npat = re.compile(rf"{core}\b{_GAP}\b(?:{_OP_VERBS}|{_LEGAL_VERBS})\b"
                          rf"\s+(?:in|during)\s+(?:[A-Za-z]+\s+){{0,2}}{_YR}", re.I)
        hit = _earliest_bound(npat, text, iy)
        if hit:
            take(hit[0], hit[1], "prospectus_subject_name")
            return out
    # Tier 4: within a Corporate-Information / Our-Company window
    wm = _AGE_WINDOW_HEAD.search(text)
    if wm:
        window = text[wm.start():wm.start() + 1500]
        hit = _earliest_bound(_AGE_FALLBACK[0], window, iy)
        if hit:
            take(hit[0], hit[1], "prospectus_window")
            return out
    # Tier 5: original whole-document patterns, but reject person/other-company
    # bios (e.g. "which he founded in 2006") -> stays MISSING rather than wrong.
    for pat in _AGE_FALLBACK:
        for m in pat.finditer(text):
            yr = int(m.group(1))
            if not (1850 <= yr <= iy):
                continue
            if _NEG_CTX.search(text[max(0, m.start() - 30):m.start()]):
                continue
            take(yr, text[max(0, m.start() - 30):m.end() + 30], "prospectus_regex_fallback")
            return out
    return out


# --- FIELD 3: underwriter_rank ----------------------------------------------
def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[.,&]", " ", s)
    s = re.sub(r"\b(co|llc|inc|incorporated|securities|company|lp|plc|group)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()

# precompiled token-flexible regex per rank key
UW_REGEX = {k: re.compile(r"\b" + r"\W+".join(map(re.escape, k.split())) + r"\b")
            for k in UW_RANKS}


def field_underwriter(cik, url_424b):
    out = {"underwriter_rank": None, "lead_underwriter_clean": None,
           "underwriter_rank_source": "MISSING"}
    raw = get_html(cik, url_424b, B424_CACHE)
    if raw is None:
        return out
    cover = html_text(raw).lower()[:12000]           # cover-page region
    best_key, best_pos = None, len(cover) + 1
    for k, rx in UW_REGEX.items():
        m = rx.search(cover)
        if m and m.start() < best_pos:
            best_key, best_pos = k, m.start()
    if best_key:
        out.update(underwriter_rank=UW_RANKS[best_key],
                   lead_underwriter_clean=best_key,
                   underwriter_rank_source="lookup_table")
        return out
    # no dict bank found: surface a candidate near an underwriter marker
    mk = re.search(r"(book[- ]running manager|joint book|representative[s]? of the underwriter|underwritten by)", cover)
    if mk:
        cand = cover[mk.end():mk.end() + 60].strip(" :.,-")
        out["lead_underwriter_clean"] = cand[:50]
        out["underwriter_rank_source"] = "UNMATCHED"
    return out


# --- FIELD 4: home_country --------------------------------------------------
INC_PAT = re.compile(
    r"(?:incorporated|organized|existing)\s+(?:in|under the laws of)\s+(?:the\s+)?([A-Z][\w' ]{2,40}?)\b"
    r"|\b([A-Z][\w' ]{2,30}?)\s+exempted\s+company", re.I)


SHELL_JURISDICTIONS = {"Cayman Islands", "British Virgin Islands", "Bermuda"}


def _match_country(span: str, exclude_shell: bool = False):
    low = span.lower()
    for c in sorted(COUNTRIES, key=len, reverse=True):
        if exclude_shell and c in SHELL_JURISDICTIONS:
            continue
        if c.lower() in low:
            return "United Kingdom" if c in ("England",) else (
                   "China" if "china" in c.lower() else c)
    return None


def _match_city(text_low: str):
    for city, country in CITY_TO_COUNTRY.items():
        if city in text_low:
            return country
    return None


def field_home_country(cik, foreign, url):
    if int(foreign) == 0:
        return {"home_country": "US", "country_incorporation": "US",
                "country_operations": "US", "country_mismatch_flag": 0,
                "home_country_source": "domestic_default"}
    out = {"home_country": None, "country_incorporation": None,
           "country_operations": None, "country_mismatch_flag": 0,
           "home_country_source": "MISSING"}
    raw = get_html(cik, url, FILING_CACHE, prefer_raw=True)
    if raw is None:
        return out
    text = html_text(raw)
    head = text[:60000]

    # incorporation: scan around 'incorporated/under the laws of'
    inc = None
    for m in re.finditer(r"(incorporated|organized|under the laws of|exempted company)", head, re.I):
        inc = _match_country(head[max(0, m.start() - 20):m.start() + 60])
        if inc:
            break

    # operations / HQ: cue-anchored country-then-city, broadened cues + window
    ops = None
    for cue in (r"headquarter\w*", r"are headquartered", r"principal executive offices",
                r"principal place of business", r"principal operations",
                r"based in", r"our operations are", r"with operations (?:in|primarily)",
                r"operations are (?:primarily |mainly )?(?:located |conducted )?in",
                r"our (?:main |primary )?(?:business|operations)"):
        for m in re.finditer(cue, head, re.I):
            win = head[m.start():m.start() + 200]
            # operations is the real home; a tax-shell jurisdiction (Cayman/BVI/
            # Bermuda) is never a true operations country, so skip it and keep
            # scanning for the genuine operating location.
            ops = _match_country(win, exclude_shell=True) or _match_city(win.lower())
            if ops:
                break
        if ops:
            break
    # fallback: cover/summary address block often names the HQ city
    if ops is None:
        ops = _match_city(head[:8000].lower())

    # Never record a pure tax-shell jurisdiction as the home country: if a row
    # incorporates in Cayman/BVI/Bermuda and operations can't be found, leave
    # home_country MISSING for manual review rather than asserting the shell.
    SHELL = {"Cayman Islands", "British Virgin Islands", "Bermuda"}
    home = ops if ops else (inc if (inc and inc not in SHELL) else None)
    out.update(country_incorporation=inc, country_operations=ops,
               country_mismatch_flag=int(bool(inc and ops and inc != ops)))
    if home:
        out.update(home_country=home, home_country_source="prospectus")
    return out


# --- driver -----------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    for d in (SUB_CACHE, FILING_CACHE, B424_CACHE):
        d.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SRC, dtype={"cik": str})
    df["cik"] = df["cik"].str.strip().str.zfill(10)
    work = df.head(args.limit) if args.limit else df
    total = len(work)

    add_cols = ["sic_code", "tech_dummy", "tech_dummy_source",
                "founding_year", "firm_age", "firm_age_source",
                "underwriter_rank", "lead_underwriter_clean", "underwriter_rank_source",
                "home_country", "country_incorporation", "country_operations",
                "country_mismatch_flag", "home_country_source"]
    for c in add_cols:
        if c not in df.columns:
            df[c] = pd.NA

    unmatched_uw, age_fail, sentences = [], [], []
    for n, (i, row) in enumerate(work.iterrows(), 1):
        cik = row["cik"]
        url_init = clean_field(row.get("filing_doc_url_initial"))
        url_424b = clean_field(row.get("filing_doc_url_424b"))
        name = str(row.get("company_name", ""))[:32]

        try:
            t = field_tech(cik)
        except Exception as e:
            t = {"sic_code": None, "tech_dummy": None, "tech_dummy_source": "MISSING"}
        try:
            a = field_firm_age(cik, url_init, row.get("ipo_year"), row.get("company_name"))
        except Exception:
            a = {"founding_year": None, "firm_age": None, "firm_age_source": "MISSING", "_firm_age_sentence": ""}
        try:
            u = field_underwriter(cik, url_424b)
        except Exception:
            u = {"underwriter_rank": None, "lead_underwriter_clean": None, "underwriter_rank_source": "MISSING"}
        try:
            h = field_home_country(cik, row.get("foreign", 0), url_init)
        except Exception:
            h = {"home_country": None, "country_incorporation": None, "country_operations": None,
                 "country_mismatch_flag": 0, "home_country_source": "MISSING"}

        for d in (t, a, u, h):
            for k, v in d.items():
                if k.startswith("_"):
                    continue
                df.at[i, k] = v

        if a["firm_age_source"] == "MISSING":
            age_fail.append((cik, name))
        elif a.get("_firm_age_sentence"):
            sentences.append((cik, name, a["founding_year"], a["_firm_age_sentence"].strip()))
        if u["underwriter_rank_source"] == "UNMATCHED":
            unmatched_uw.append((cik, name, u.get("lead_underwriter_clean")))

        print(f"[{n}/{total}] {cik} {name:<32} sic={t['sic_code']} tech={t['tech_dummy']} "
              f"age={a['firm_age']} uw={u['underwriter_rank']} home={h['home_country']}")

    df.to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({len(df)} rows)")

    # --- coverage report -----------------------------------------------------
    sub = df.head(args.limit) if args.limit else df
    dom = sub[sub["foreign"] == 0]
    forn = sub[sub["foreign"] == 1]
    fields = {"tech_dummy": "tech_dummy_source", "firm_age": "firm_age_source",
              "underwriter_rank": "underwriter_rank_source", "home_country": "home_country_source"}
    rep = []
    print("\n=== COVERAGE (filled / n) ===")
    for f, src in fields.items():
        def ok(g):
            return g[f].notna().sum(), len(g)
        for label, g in (("all", sub), ("domestic", dom), ("foreign", forn)):
            k, nn = ok(g)
            pct = 100 * k / nn if nn else 0
            rep.append({"field": f, "cohort": label, "filled": k, "n": nn, "pct": round(pct, 1)})
            if label == "all":
                print(f"  {f:<18} all {k:>4}/{nn} ({pct:4.0f}%)  "
                      f"dom {ok(dom)[0]}/{len(dom)}  for {ok(forn)[0]}/{len(forn)}")
    pd.DataFrame(rep).to_csv(COVERAGE, index=False)
    print(f"coverage -> {COVERAGE}")

    print(f"\n=== firm_age sample matches ({min(8, len(sentences))} of {len(sentences)}) ===")
    for cik, name, yr, sent in sentences[:8]:
        print(f"  {name} ({yr}): ...{sent}...")
    print(f"\n=== UNMATCHED underwriters ({len(unmatched_uw)}) -> extend UW_RANKS ===")
    for cik, name, cand in unmatched_uw[:25]:
        print(f"  {cik} {name}: candidate={cand!r}")
    print(f"\n=== firm_age failures: {len(age_fail)} (list saved nowhere; sample) ===")
    for cik, name in age_fail[:15]:
        print(f"  {cik} {name}")


if __name__ == "__main__":
    main()
