"""Pipeline entry point.

Usage (from the Dissertation folder, using the CPython that has the deps):
  python -m ipo_pipeline.run discover                 # build Cohort B F-1 list
  python -m ipo_pipeline.run sample                   # 10 domestic + 10 foreign
  python -m ipo_pipeline.run full --cohort A          # full domestic run
  python -m ipo_pipeline.run full --cohort B          # full foreign run
  python -m ipo_pipeline.run full --cohort AB         # everything

Runs incrementally: each completed row is appended to the output CSV and
skipped on re-run, so the job can be stopped and resumed at any time.
"""
from __future__ import annotations

import argparse
import csv
import sys

from . import config, discovery, cohorts
from .assemble import build_row, OUTPUT_COLUMNS
from .edgar import EdgarClient
from .utils import force_utf8, get_logger

log = get_logger()


# Persisted alongside the data columns so resume can skip already-done rows.
# Cohort B seeds carry a CIK (unique); Cohort A seeds (from Ritter) have no CIK
# until build_row resolves one, so they are keyed on ticker + Ritter name +
# offer date. The Ritter name/date disambiguate the ~28 SPAC tickers that are
# recycled across vintages (a plain ticker key would collide and undercollect).
FIELDNAMES = OUTPUT_COLUMNS + ["seed_key"]


def _row_key(seed: dict) -> str:
    if seed.get("cik"):
        return seed["cik"]
    return "{}|{}|{}|{}".format(seed.get("cohort"), seed.get("ticker"),
                                seed.get("ritter_name"), seed.get("offer_date"))


def _done_keys(path) -> set[str]:
    """Keys already present in the output, read from the persisted seed_key."""
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sk = r.get("seed_key")
                if sk:
                    done.add(sk)
    return done


def _append_row(path, row: dict):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def run_seeds(ec: EdgarClient, seeds: list[dict], out_path, label: str):
    done = _done_keys(out_path)
    total = len(seeds)
    done_n = ok_n = 0
    for i, seed in enumerate(seeds, 1):
        key = _row_key(seed)
        if key in done:
            continue
        name = seed.get("ritter_name") or seed.get("ticker")
        try:
            row = build_row(ec, seed)
        except Exception as e:                       # never let one issuer kill the run
            log.exception("UNHANDLED on %s (%s): %s", name, key, e)
            row = {c: None for c in OUTPUT_COLUMNS}
            row.update({"cohort": seed["cohort"], "ticker": seed.get("ticker"),
                        "company_name": name, "status_flags": "EXCEPTION",
                        "notes": str(e), "n_failures": 99})
        row["seed_key"] = key
        _append_row(out_path, row)
        done.add(key)
        done_n += 1
        if row.get("n_failures", 99) <= 2:
            ok_n += 1
        log.info("[%s %d/%d] %-32s offer=%s close=%s fails=%s",
                 label, i, total, str(name)[:32],
                 row.get("offer_price"), row.get("first_day_close"),
                 row.get("n_failures"))
    log.info("%s complete: processed %d new rows (%d clean) -> %s",
             label, done_n, ok_n, out_path)


def cmd_discover(args):
    ec = EdgarClient()
    discovery.discover_f1(ec)


def cmd_sample(args):
    ec = EdgarClient()
    # 10 domestic from Ritter (with tickers, spread across years)
    a = [s for s in cohorts.load_cohort_a() if s["ticker"]]
    a_sample = a[:: max(1, len(a) // 10)][:10]

    # 10 foreign from F-1 discovery (run a small in-window slice if not yet done)
    recs = discovery.load_discovery()
    if not recs:
        log.info("no discovery file yet; scanning 2023 Q1-Q2 for a sample")
        recs = discovery.discover_f1(ec, year_range=[2023], quarters=(1, 2), save=True)
    b_seeds = cohorts.load_cohort_b(recs)
    b_sample = b_seeds[:10]

    run_seeds(ec, a_sample, config.SAMPLE_CSV, "A-sample")
    run_seeds(ec, b_sample, config.SAMPLE_CSV, "B-sample")


def cmd_full(args):
    ec = EdgarClient()
    if "A" in args.cohort:
        run_seeds(ec, cohorts.load_cohort_a(), config.OUTPUT_CSV, "Cohort-A")
    if "B" in args.cohort:
        recs = discovery.load_discovery() or discovery.discover_f1(ec)
        run_seeds(ec, cohorts.load_cohort_b(recs), config.OUTPUT_CSV, "Cohort-B")


def main(argv=None):
    force_utf8()
    p = argparse.ArgumentParser(description="IPO data-collection pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover", help="enumerate F-1 issuers (Cohort B)")
    sub.add_parser("sample", help="20-row test sample (10 domestic + 10 foreign)")
    pf = sub.add_parser("full", help="full collection run")
    pf.add_argument("--cohort", default="AB", choices=["A", "B", "AB"])
    args = p.parse_args(argv)

    {"discover": cmd_discover, "sample": cmd_sample, "full": cmd_full}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
