"""Rate-limited, disk-cached client for SEC EDGAR.

All raw responses (JSON, HTML, form.idx) are cached to disk so re-runs never
re-download. Every network call is paced to stay under SEC's 10 req/sec
fair-access limit and wrapped so a single failure returns None instead of
killing the run.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import requests

from . import config
from .utils import get_logger, cik10, parse_idx_date

log = get_logger()


class EdgarClient:
    SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik10}.json"
    TICKERS_EXCH = "https://www.sec.gov/files/company_tickers_exchange.json"
    FORM_IDX = "https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{qtr}/form.idx"
    FTS = "https://efts.sec.gov/LATEST/search-index?q={q}&forms={forms}"
    ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{doc}"
    FILING_INDEX = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/index.json"

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": config.USER_AGENT,
            "Accept-Encoding": "gzip, deflate",
        })
        self._last_req = 0.0
        self._ticker_map: dict[str, dict] | None = None
        self._cik_map: dict[str, dict] | None = None

    # --- core fetch --------------------------------------------------------
    def _throttle(self):
        dt = time.monotonic() - self._last_req
        if dt < config.MIN_REQUEST_INTERVAL:
            time.sleep(config.MIN_REQUEST_INTERVAL - dt)
        self._last_req = time.monotonic()

    @staticmethod
    def _cache_path(url: str, host: str) -> Path:
        h = hashlib.sha1(url.encode("utf-8")).hexdigest()
        base = config.INDEX_CACHE if host == "idx" else config.HTTP_CACHE
        return base / f"{h}.cache"

    def _fetch(self, url: str, *, cache: bool = True, host: str = "http",
               retries: int = 3) -> bytes | None:
        """GET with disk cache, throttling and retries. Returns bytes or None."""
        cp = self._cache_path(url, host)
        if cache and cp.exists():
            return cp.read_bytes()

        for attempt in range(1, retries + 1):
            try:
                self._throttle()
                resp = self.session.get(url, timeout=60)
                if resp.status_code == 200:
                    if cache:
                        cp.write_bytes(resp.content)
                    return resp.content
                if resp.status_code == 404:
                    log.debug("404 %s", url)
                    return None
                # 403/429/5xx -> back off and retry
                wait = min(2 ** attempt, 10)
                log.warning("HTTP %s on %s (attempt %d) backoff %ss",
                            resp.status_code, url, attempt, wait)
                time.sleep(wait)
            except requests.RequestException as e:
                wait = min(2 ** attempt, 10)
                log.warning("net error %s on %s (attempt %d) backoff %ss",
                            e.__class__.__name__, url, attempt, wait)
                time.sleep(wait)
        log.error("GIVE UP %s", url)
        return None

    def get_json(self, url: str, **kw):
        raw = self._fetch(url, **kw)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            log.warning("bad json %s", url)
            return None

    def get_bytes(self, url: str, **kw) -> bytes | None:
        return self._fetch(url, **kw)

    # --- ticker / exchange directory --------------------------------------
    def _load_ticker_directory(self):
        if self._ticker_map is not None:
            return
        j = self.get_json(self.TICKERS_EXCH)
        self._ticker_map, self._cik_map = {}, {}
        if not j:
            log.error("could not load company_tickers_exchange.json")
            return
        fields = j["fields"]
        i_cik, i_name = fields.index("cik"), fields.index("name")
        i_tic, i_exc = fields.index("ticker"), fields.index("exchange")
        for row in j["data"]:
            rec = {
                "cik": cik10(row[i_cik]),
                "name": row[i_name],
                "ticker": (row[i_tic] or "").upper(),
                "exchange": row[i_exc] or "",
            }
            if rec["ticker"]:
                self._ticker_map.setdefault(rec["ticker"], rec)
            # keep first ticker seen per CIK (primary)
            self._cik_map.setdefault(rec["cik"], rec)
        log.info("loaded ticker directory: %d tickers", len(self._ticker_map))

    def resolve_ticker(self, ticker: str) -> dict | None:
        """ticker -> {cik, name, ticker, exchange} using the live SEC directory."""
        if not ticker:
            return None
        self._load_ticker_directory()
        return self._ticker_map.get(ticker.upper())

    def exchange_for_cik(self, cik) -> str | None:
        self._load_ticker_directory()
        rec = self._cik_map.get(cik10(cik))
        return rec["exchange"] if rec else None

    def ticker_for_cik(self, cik) -> str | None:
        self._load_ticker_directory()
        rec = self._cik_map.get(cik10(cik))
        return rec["ticker"] if rec and rec.get("ticker") else None

    # --- full-text search (name -> CIK fallback) --------------------------
    def search_company(self, name: str, forms: str = "S-1,F-1") -> list[dict]:
        """EDGAR full-text search; returns candidate hits with cik/name/form.
        Covers filings from 2001+, which spans the 2014-2024 study window."""
        from urllib.parse import quote
        q = quote(f'"{name}"')
        url = self.FTS.format(q=q, forms=quote(forms))
        j = self.get_json(url)
        hits = []
        if not j:
            return hits
        for h in j.get("hits", {}).get("hits", []):
            src = h.get("_source", {})
            ciks = src.get("ciks") or []
            disp = src.get("display_names") or []
            hits.append({
                "cik": cik10(ciks[0]) if ciks else None,
                "name": disp[0] if disp else "",
                "form": src.get("file_type") or src.get("root_form"),
                "date": src.get("file_date"),
            })
        return hits

    # --- submissions -------------------------------------------------------
    def submissions(self, cik) -> dict | None:
        """Full submission history (merges paginated older-filings files)."""
        c10 = cik10(cik)
        base = self.get_json(self.SUBMISSIONS.format(cik10=c10))
        if not base:
            return None
        recent = base["filings"]["recent"]
        merged = {k: list(v) for k, v in recent.items()}
        for extra in base["filings"].get("files", []):
            ej = self.get_json(
                f"https://data.sec.gov/submissions/{extra['name']}")
            if ej:
                for k, v in ej.items():
                    if k in merged:
                        merged[k].extend(v)
        base["filings"]["all"] = merged
        return base

    def list_filings(self, cik, form_prefixes: tuple[str, ...]) -> list[dict]:
        """Return filings whose form matches any prefix, oldest first."""
        sub = self.submissions(cik)
        if not sub:
            return []
        f = sub["filings"]["all"]
        out = []
        for i, form in enumerate(f["form"]):
            if any(form == p or form.startswith(p) for p in form_prefixes):
                out.append({
                    "form": form,
                    "accession": f["accessionNumber"][i],
                    "filingDate": f["filingDate"][i],
                    "primaryDocument": f["primaryDocument"][i],
                })
        out.sort(key=lambda r: r["filingDate"])
        return out

    # --- filing documents --------------------------------------------------
    def filing_doc_url(self, cik, accession: str, doc: str) -> str:
        return self.ARCHIVE.format(cik=int(cik),
                                   acc_nodash=accession.replace("-", ""), doc=doc)

    def primary_document_html(self, cik, accession: str, primary_doc: str):
        """Fetch the primary filing document HTML bytes (cached)."""
        if not primary_doc:
            # fall back to the filing index to find a primary .htm
            primary_doc = self._guess_primary_doc(cik, accession)
            if not primary_doc:
                return None, None
        url = self.filing_doc_url(cik, accession, primary_doc)
        return self.get_bytes(url), url

    def _guess_primary_doc(self, cik, accession: str) -> str | None:
        idx = self.get_json(self.FILING_INDEX.format(
            cik=int(cik), acc_nodash=accession.replace("-", "")))
        if not idx:
            return None
        items = idx.get("directory", {}).get("item", [])
        htmls = [it["name"] for it in items
                 if it["name"].lower().endswith((".htm", ".html"))]
        if not htmls:
            return None
        # prefer the largest html (the prospectus body)
        sizes = {it["name"]: int(it.get("size", 0) or 0) for it in items}
        htmls.sort(key=lambda n: sizes.get(n, 0), reverse=True)
        return htmls[0]

    # --- full index (Cohort B discovery) ----------------------------------
    def iter_form_index(self, year: int, qtr: int):
        """Yield dicts for every filing in a quarterly form.idx (cached)."""
        url = self.FORM_IDX.format(year=year, qtr=qtr)
        raw = self.get_bytes(url, host="idx")
        if raw is None:
            log.warning("no form.idx for %d Q%d", year, qtr)
            return
        text = raw.decode("latin-1", errors="replace")
        started = False
        # rows: FormType  Company Name  CIK  Date(YYYY-MM-DD)  edgar/data/.../acc.txt
        row_re = re.compile(
            r"^(\S.*?)\s{2,}(.+?)\s{2,}(\d+)\s+(\d{4}-\d{2}-\d{2})\s+(\S+)\s*$")
        for line in text.splitlines():
            if not started:
                if line.startswith("---"):
                    started = True
                continue
            m = row_re.match(line)
            if not m:
                continue
            form, name, cik, date, path = m.groups()
            yield {
                "form": form.strip(),
                "company": name.strip(),
                "cik": cik10(cik),
                "date": parse_idx_date(date),
                "path": path.strip(),
                "accession": self._acc_from_path(path),
            }

    @staticmethod
    def _acc_from_path(path: str) -> str | None:
        m = re.search(r"(\d{10}-\d{2}-\d{6})", path)
        return m.group(1) if m else None
