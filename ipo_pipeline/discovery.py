"""Cohort B discovery: enumerate every F-1 / F-1/A on EDGAR 2014-2024 from the
quarterly full-index files and dedupe to the earliest F-1 per issuer (CIK)."""
from __future__ import annotations

import csv

from . import config
from .edgar import EdgarClient
from .utils import get_logger

log = get_logger()


def discover_f1(ec: EdgarClient, year_range=None, quarters=None,
                save: bool = True) -> list[dict]:
    """Walk form.idx for the study window, keep F-1 / F-1/A, dedupe per CIK.

    Returns one record per issuer: earliest base F-1 preferred, else earliest
    F-1/A. Each record: cik, company, first_f1_date, first_f1_accession, form.

    By default scans from START_YEAR-LOOKBACK so issuers whose F-1 predates the
    window but whose IPO (424B) lands in-window are still discovered; the actual
    in-window decision is made later from the 424B date.
    """
    years = year_range or range(
        config.START_YEAR - config.DISCOVERY_LOOKBACK_YEARS, config.END_YEAR + 1)
    qtrs = quarters or (1, 2, 3, 4)
    best: dict[str, dict] = {}
    n_seen = 0
    for y in years:
        for q in qtrs:
            for r in ec.iter_form_index(y, q):
                if r["form"] not in ("F-1", "F-1/A"):
                    continue
                if r["date"] is None or r["accession"] is None:
                    continue
                n_seen += 1
                cik = r["cik"]
                cur = best.get(cik)
                rec = {
                    "cik": cik,
                    "company": r["company"],
                    "first_f1_date": r["date"],
                    "first_f1_accession": r["accession"],
                    "form": r["form"],
                }
                if cur is None:
                    best[cik] = rec
                    continue
                # prefer a base F-1 over an /A; among same class prefer earliest
                cur_base = cur["form"] == "F-1"
                rec_base = rec["form"] == "F-1"
                if rec_base and not cur_base:
                    best[cik] = rec
                elif rec_base == cur_base and rec["first_f1_date"] < cur["first_f1_date"]:
                    best[cik] = rec
            log.info("discovery %d Q%d: %d F-1 filings seen, %d unique issuers",
                     y, q, n_seen, len(best))
    records = sorted(best.values(), key=lambda r: r["first_f1_date"])
    if save:
        _save(records)
    return records


def _save(records: list[dict]):
    with open(config.COHORT_B_DISCOVERY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cik", "company", "first_f1_date",
                                          "first_f1_accession", "form"])
        w.writeheader()
        for r in records:
            row = dict(r)
            row["first_f1_date"] = r["first_f1_date"].isoformat()
            w.writerow(row)
    log.info("saved %d F-1 issuers -> %s", len(records), config.COHORT_B_DISCOVERY_CSV)


def load_discovery() -> list[dict]:
    if not config.COHORT_B_DISCOVERY_CSV.exists():
        return []
    out = []
    with open(config.COHORT_B_DISCOVERY_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(row)
    return out
