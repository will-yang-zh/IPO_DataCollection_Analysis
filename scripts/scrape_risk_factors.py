"""Scrape the Risk Factors section from each IPO's initial SEC filing.

For every row of the input CSV (default: the usable analysis set), fetch the
initial S-1/F-1 primary document, extract the Risk Factors section, and write
risk_text/{cik}.md with a small YAML-style header. Raw HTML is cached to
raw_html/{cik}.html (seeded from the ipo_pipeline sha1 URL cache when
available, so re-scrapes of already-collected filings do zero network I/O).

Usage (from E:\\Dissertation, with the AppData CPython):
  python scrape_risk_factors.py --limit 5          # test on first 5 rows
  python scrape_risk_factors.py                    # full run
  python scrape_risk_factors.py --force            # re-extract everything

Outputs:
  risk_text/{cik}.md   extracted Risk Factors (one per company)
  raw_html/{cik}.html  raw primary document (cache)
  scrape_log.csv       one row per CIK: status / word_count / note
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

# --- config ------------------------------------------------------------------
CONTACT = "William Yang research will.yang.zh@gmail.com"   # placeholder, replace me
HEADERS = {"User-Agent": CONTACT, "Accept-Encoding": "gzip, deflate"}
MIN_INTERVAL = 1.0 / 8.0                            # SEC fair-access: <=8 req/s
SHORT_WORDS = 2000                                  # under this => parse-failure flag

ROOT = Path(__file__).resolve().parent.parent          # project root (scripts/..)
DEFAULT_CSV = ROOT / "data" / "interim" / "ipo_analysis_usable.csv"
PIPELINE_HTTP_CACHE = ROOT / "ipo_data" / "cache" / "http"   # sha1(url).cache
RISK_DIR = ROOT / "risk_text"
RAW_DIR = ROOT / "raw_html"
LOG_CSV = ROOT / "reports" / "scrape_log.csv"

# Section that ends Risk Factors. Order does not matter; first boundary line
# encountered after the heading wins. Covers S-1 and F-1 phrasings.
NEXT_SECTION_PATTERNS = [
    r"use of proceeds",
    r"special note regarding forward[\s\-]looking statements(?:\s+and\s+.{0,50})?",
    r"(?:cautionary (?:note|statement)|note) (?:regarding|about|concerning) forward[\s\-]looking statements",
    r"forward[\s\-]looking statements",
    r"cautionary statement.*",
    r"dividend policy",
    r"dividends and dividend policy",
    r"capitalization",
    r"dilution",
    r"exchange rate information",
    r"market(?:,? industry)? and industry data",
    r"industry and market data",
    r"enforceability of civil liabilities",
    r"enforcement of civil liabilities",
]
RISK_RE = re.compile(r"^(?:item\s+\d+[a-z]?\.?\s*)?risk\s+factors\.?:?$", re.I)
NEXT_RE = re.compile(
    r"^(?:item\s+\d+[a-z]?\.?\s*)?(?:" + "|".join(NEXT_SECTION_PATTERNS) + r")\.?:?$",
    re.I,
)
PAGE_NUM_RE = re.compile(r"^(?:-\s*)?(?:\d{1,4}|[ivxlc]{1,7})(?:\s*-)?$", re.I)
TOC_LINE_RE = re.compile(r"^table of contents$", re.I)

_last_req = 0.0


def _throttle():
    global _last_req
    wait = MIN_INTERVAL - (time.monotonic() - _last_req)
    if wait > 0:
        time.sleep(wait)
    _last_req = time.monotonic()


def fetch(session: requests.Session, url: str) -> bytes | None:
    """Rate-limited GET. Returns bytes or None (never raises)."""
    for attempt in (1, 2, 3):
        try:
            _throttle()
            r = session.get(url, timeout=60)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
            time.sleep(2 * attempt)            # 403/429/5xx: back off, retry
        except requests.RequestException:
            time.sleep(2 * attempt)
    return None


def pipeline_cached(url: str) -> bytes | None:
    """Reuse the ipo_pipeline disk cache (sha1(url).cache) if present."""
    p = PIPELINE_HTTP_CACHE / (hashlib.sha1(url.encode("utf-8")).hexdigest() + ".cache")
    return p.read_bytes() if p.exists() else None


def clean_field(v) -> str | None:
    """CSV field -> stripped string, treating NaN/'nan'/'none' as missing."""
    s = str(v).strip()
    return s if s and s.lower() not in ("nan", "none") else None


def submissions_fallback(session: requests.Session, cik: str,
                         form_type: str | None) -> tuple[str | None, str | None]:
    """Resolve the earliest S-1/F-1 from the EDGAR submissions JSON.

    Returns (doc_url, accession); doc_url may be None when the submission
    record lacks a primaryDocument (caller can still use the accession).
    The ipo_pipeline cached this JSON for every collected CIK, so this is
    usually a disk read, not a network call.
    """
    import json
    c10 = cik.zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{c10}.json"
    raw = pipeline_cached(url) or fetch(session, url)
    if raw is None:
        return None, None
    try:
        data = json.loads(raw)
    except Exception:
        return None, None
    # Always search both forms: the dataset's form_type comes from cohort
    # membership, but e.g. Fiverr sits in the Ritter "domestic" cohort while
    # its actual registration statement is an F-1.
    forms = ["S-1", "F-1"]
    amended = {f + "/A" for f in forms}
    best = None                      # (priority, filingDate, accession, primaryDoc)

    def scan(block):
        nonlocal best
        accs = block.get("accessionNumber", [])
        for i in range(len(accs)):
            ft = block["form"][i]
            if ft in forms or ft in amended:
                key = (0 if ft in forms else 1, block["filingDate"][i])
                if best is None or key < best[:2]:
                    docs = block.get("primaryDocument") or []
                    best = (*key, accs[i], docs[i] if i < len(docs) else "")

    scan(data.get("filings", {}).get("recent", {}))
    if best is None:                 # S-1 may predate the 'recent' window
        for extra in data.get("filings", {}).get("files", []):
            u2 = "https://data.sec.gov/submissions/" + extra["name"]
            raw2 = pipeline_cached(u2) or fetch(session, u2)
            if raw2:
                try:
                    scan(json.loads(raw2))
                except Exception:
                    pass
    if best is None:
        return None, None
    _, _, acc, doc = best
    if doc:
        return (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
                f"{acc.replace('-', '')}/{doc}"), acc
    return None, acc


def fallback_url(session: requests.Session, cik: str, accession: str) -> str | None:
    """Build the primary-doc URL from the accession's index.json (largest .htm)."""
    if not accession:
        return None
    acc = accession.replace("-", "")
    base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}"
    raw = pipeline_cached(f"{base}/index.json") or fetch(session, f"{base}/index.json")
    if raw is None:
        return None
    try:
        import json
        items = json.loads(raw)["directory"]["item"]
        htms = [i for i in items
                if i["name"].lower().endswith((".htm", ".html"))
                and "index" not in i["name"].lower()]
        if not htms:
            return None
        doc = max(htms, key=lambda i: int(i.get("size") or 0))
        return f"{base}/{doc['name']}"
    except Exception:
        return None


def get_html(session: requests.Session, cik: str, url: str | None,
             accession: str | None, form_type: str | None
             ) -> tuple[bytes | None, str | None, str]:
    """Return (html, source_url, note). Tries raw_html cache, pipeline cache, network.

    URL resolution chain: CSV url -> accession index.json -> submissions JSON
    (earliest S-1/F-1) -> submissions accession + index.json.
    """
    cached = RAW_DIR / f"{cik}.html"
    if cached.exists():
        # source url unknown from cache alone; keep the csv url for the header
        return cached.read_bytes(), url, "raw_html cache"
    how = "csv url"
    if not url and accession:
        url = fallback_url(session, cik, accession)
        how = "index.json fallback"
    if not url:
        url, acc2 = submissions_fallback(session, cik, form_type)
        how = "submissions fallback"
        if not url and acc2:
            url = fallback_url(session, cik, acc2)
            how = "submissions+index.json fallback"
    if not url:
        return None, None, "no initial-filing url resolvable"
    raw = pipeline_cached(url)
    note = f"pipeline cache ({how})" if raw is not None else f"downloaded ({how})"
    if raw is None:
        raw = fetch(session, url)
    if raw is None:
        return None, url, f"fetch failed ({how}: {url})"
    cached.write_bytes(raw)
    return raw, url, note


# --- extraction ---------------------------------------------------------------
def html_to_lines(raw: bytes) -> list[str]:
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    # Small-caps headings are typeset as R<SMALL>ISK</SMALL> F<SMALL>ACTORS</SMALL>;
    # get_text("\n") would split that into R/ISK/F/ACTORS fragments no joiner can
    # reliably reassemble. Unwrap + smooth restores 'RISK FACTORS' as one string.
    for tag in soup.find_all("small"):
        tag.unwrap()
    soup.smooth()
    text = soup.get_text("\n")
    lines = []
    for ln in text.split("\n"):
        ln = re.sub(r"[​‌‍﻿­]", "", ln)  # zero-width/soft hyphen
        ln = re.sub(r"[   ]", " ", ln)   # nbsp variants
        ln = re.sub(r"\s+", " ", ln).strip()
        if ln:
            lines.append(ln)
    return lines


def _match_heading(lines: list[str], i: int, rx: re.Pattern) -> int:
    """Heading match tolerating HTML line-splits, including mid-word ones:
    'RISK'/'FACTORS', 'F'/'ORWARD-LOOKING STATEMENTS', and
    'SPECIAL NOTE REGARDING FO'/'RWARD-LOOKING STATEMENTS' all match.
    Returns the number of lines consumed, 0 = no match."""
    if rx.match(lines[i]):
        return 1
    if len(lines[i].split()) > 6:
        return 0
    texts = {lines[i]}
    for k in (1, 2):
        if i + k >= len(lines) or len(lines[i + k].split()) > 4:
            return 0
        # a fragment may end mid-word, so try space and no-space joins
        texts = {t + sep + lines[i + k] for t in texts for sep in (" ", "")}
        if any(rx.match(t) for t in texts):
            return k + 1
    return 0


def extract_risk_factors(lines: list[str]) -> tuple[str | None, str]:
    """Return (text, note). Picks the body occurrence = the span with most words."""
    risk_idx = [(i, h) for i in range(len(lines))
                if (h := _match_heading(lines, i, RISK_RE))]
    if not risk_idx:
        return None, "no 'Risk Factors' heading found"

    spans = []
    for i, hlen in risk_idx:
        end = len(lines)
        for j in range(i + hlen, len(lines)):
            if _match_heading(lines, j, NEXT_RE):
                end = j
                break
        body = lines[i + hlen:end]
        spans.append((sum(len(l.split()) for l in body), i, end, body))
    # Prefer spans that end at a recognized boundary: an unbounded (EOF) span is
    # almost always a stray cross-reference heading swallowing the whole back of
    # the filing, and max-words would otherwise reward exactly that overrun.
    bounded = [s for s in spans if s[2] < len(lines)]
    if bounded:
        # Headings sharing one boundary are the summary sub-heading + the body
        # heading (and sometimes running page-headers). Pick the group at the
        # body boundary, then the *latest* heading that still yields a full
        # section -- the earlier one drags in Prospectus Summary tables.
        from collections import defaultdict
        groups = defaultdict(list)
        for s in bounded:
            groups[s[2]].append(s)
        grp = sorted(max(groups.values(), key=lambda g: max(x[0] for x in g)),
                     key=lambda s: s[1])
        if len(grp) >= 4:                  # running page-header: every page of the
            chosen = grp[0]                # section repeats the heading; first = start
        else:
            full = [s for s in grp if s[0] >= SHORT_WORDS]
            chosen = full[-1] if full else max(grp)
    else:
        chosen = max(spans)                # TOC occurrence has a tiny span
    words, i, end, body = chosen
    note = f"heading at line {i}, boundary '{lines[end] if end < len(lines) else 'EOF'}'"

    # drop page furniture: page numbers, TOC backlinks, repeated headers/footers
    from collections import Counter
    freq = Counter(l for l in body if len(l) < 80)
    cleaned = []
    for ln in body:
        if PAGE_NUM_RE.match(ln) or TOC_LINE_RE.match(ln):
            continue
        if len(ln) < 80 and freq[ln] >= 5:   # running header/footer on every page
            continue
        cleaned.append(ln)

    # merge hard-wrapped fragments into paragraphs: a line not ending in
    # sentence punctuation flows into the next
    paras, buf = [], ""
    for ln in cleaned:
        buf = (buf + " " + ln).strip() if buf else ln
        if re.search(r"[.!?:;”\")]$", ln) or len(ln) < 40:
            paras.append(buf)
            buf = ""
    if buf:
        paras.append(buf)
    return "\n\n".join(paras), note


def write_md(cik: str, row: pd.Series, text: str, source_url: str | None,
             words: int, flagged: bool):
    hdr = [
        "---",
        f"company_name: {row.get('company_name', '')}",
        f"cik: {cik}",
        f"form_type: {row.get('form_type', '')}",
        f"cohort: {row.get('cohort', '')}",
        f"source_url: {source_url or ''}",
        f"word_count: {words}",
        f"short_flag: {str(flagged).lower()}",
        f"extracted_at: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "---",
        "",
    ]
    (RISK_DIR / f"{cik}.md").write_text("\n".join(hdr) + text + "\n", encoding="utf-8")


def existing_ok(cik: str) -> bool:
    """True if a previous run already produced a non-flagged file for this CIK."""
    p = RISK_DIR / f"{cik}.md"
    if not p.exists():
        return False
    head = p.read_text(encoding="utf-8", errors="replace")[:600]
    return "short_flag: false" in head


# --- main ----------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Scrape Risk Factors from initial S-1/F-1 filings")
    ap.add_argument("--csv", default=str(DEFAULT_CSV), help="input dataset CSV")
    ap.add_argument("--limit", type=int, default=None, help="only process first N rows")
    ap.add_argument("--force", action="store_true", help="re-extract even if output exists")
    args = ap.parse_args(argv)

    RISK_DIR.mkdir(exist_ok=True)
    RAW_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(args.csv, dtype={"cik": str})
    df = df[df["cik"].notna() & (df["cik"].str.strip() != "")]
    df = df.drop_duplicates(subset="cik", keep="first")
    if args.limit:
        df = df.head(args.limit)

    session = requests.Session()
    session.headers.update(HEADERS)

    log_rows = []
    total = len(df)
    for n, (_, row) in enumerate(df.iterrows(), 1):
        cik = row["cik"].strip().zfill(10)
        name = str(row.get("company_name", ""))[:40]
        if not args.force and existing_ok(cik):
            print(f"[{n}/{total}] CIK {cik} SKIP (already extracted) — {name}")
            log_rows.append({"cik": cik, "company_name": name, "status": "SKIP",
                             "word_count": "", "note": "existing non-flagged output"})
            continue
        try:
            url = clean_field(row.get("filing_doc_url_initial"))
            acc = clean_field(row.get("edgar_accession_initial"))
            form = clean_field(row.get("form_type"))
            raw, src, fetch_note = get_html(session, cik, url, acc, form)
            if raw is None:
                print(f"[{n}/{total}] CIK {cik} FETCH_FAIL — {name} ({fetch_note})")
                log_rows.append({"cik": cik, "company_name": name, "status": "FETCH_FAIL",
                                 "word_count": "", "note": fetch_note})
                continue
            text, note = extract_risk_factors(html_to_lines(raw))
            if not text:
                print(f"[{n}/{total}] CIK {cik} EXTRACT_FAIL — {name} ({note})")
                log_rows.append({"cik": cik, "company_name": name, "status": "EXTRACT_FAIL",
                                 "word_count": 0, "note": note})
                continue
            words = len(text.split())
            flagged = words < SHORT_WORDS
            write_md(cik, row, text, src, words, flagged)
            status = "SHORT" if flagged else "OK"
            print(f"[{n}/{total}] CIK {cik} {status} — {words:,} words — {name}")
            log_rows.append({"cik": cik, "company_name": name, "status": status,
                             "word_count": words, "note": f"{fetch_note}; {note}"})
        except Exception as e:                       # one bad filing never kills the run
            print(f"[{n}/{total}] CIK {cik} EXTRACT_FAIL — {name} (unhandled: {e})")
            log_rows.append({"cik": cik, "company_name": name, "status": "EXTRACT_FAIL",
                             "word_count": "", "note": f"unhandled: {e}"})

    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cik", "company_name", "status", "word_count", "note"])
        w.writeheader()
        w.writerows(log_rows)

    counts = {}
    for r in log_rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("\nDone:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())), f"-> {LOG_CSV}")


if __name__ == "__main__":
    sys.exit(main())
