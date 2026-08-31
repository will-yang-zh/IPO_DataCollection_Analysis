"""Validation harness: draw a fresh, diverse sample and score field accuracy.

Run:
  python -m ipo_pipeline.validate --seed 7 --n 10

It draws N domestic (random, by seed) + N foreign (random across several years
so multiple filing-format eras are exercised), assembles each row, and prints a
scorecard. Accuracy for Cohort B is measured *conditional on a completed IPO*
(the issuer has a 424B), because most F-1 filers never IPO and legitimately
have no price data.
"""
from __future__ import annotations

import argparse
import random

from . import cohorts, discovery
from .assemble import build_row
from .edgar import EdgarClient
from .utils import force_utf8, get_logger

log = get_logger()

# foreign sample is drawn across these quarters to span formatting eras
_DIVERSE_Q = [(2019, 3), (2020, 2), (2021, 4), (2022, 2), (2023, 3), (2024, 2), (2025, 1)]

# field groups for the scorecard
_LEAF = ["offer_price", "range_low", "shares_offered", "shares_outstanding_post",
         "first_day_close", "sp500_pre15_return"]
_DERIVED = ["underpricing", "price_revision", "overhang", "market_cap_offer"]


def _diverse_foreign(ec: EdgarClient, seed: int, n: int) -> list[dict]:
    recs = []
    for y, q in _DIVERSE_Q:
        recs.extend(discovery.discover_f1(ec, year_range=[y], quarters=(q,), save=False))
    # dedupe by CIK keeping first
    seen, uniq = set(), []
    for r in recs:
        if r["cik"] in seen:
            continue
        seen.add(r["cik"])
        uniq.append(r)
    random.Random(seed).shuffle(uniq)
    return cohorts.load_cohort_b(uniq[: n * 4])[: n]   # over-draw; some won't IPO


def _draw_domestic(seed: int, n: int) -> list[dict]:
    a = [s for s in cohorts.load_cohort_a() if s["ticker"]]
    random.Random(seed).shuffle(a)
    return a[:n]


def _scorecard(rows: list[dict], label: str, completed_only_424b: bool):
    if completed_only_424b:
        pop = [r for r in rows if r.get("edgar_accession_424b")]
        denom_note = f"{len(pop)}/{len(rows)} completed an IPO (have a 424B)"
    else:
        pop = rows
        denom_note = f"{len(pop)} rows"
    print(f"\n===== {label}: {denom_note} =====")
    if not pop:
        return 0.0
    def rate(field):
        return sum(1 for r in pop if r.get(field) not in (None, "")) / len(pop)
    for f in _LEAF + _DERIVED:
        bar = "#" * int(round(rate(f) * 20))
        print(f"  {f:24s} {rate(f)*100:5.1f}%  {bar}")
    core = sum(1 for r in pop if r.get("offer_price") and r.get("first_day_close"))
    full = sum(1 for r in pop if r.get("offer_price") and r.get("first_day_close")
               and r.get("range_low") and r.get("shares_outstanding_post"))
    print(f"  --> CORE usable (offer+close):        {core/len(pop)*100:5.1f}%")
    print(f"  --> FULL usable (offer+close+range+shrs): {full/len(pop)*100:5.1f}%")

    # decision-relevant subset: operating-company IPOs (exclude SPAC / unit /
    # unresolved), the population conventionally used for underpricing studies.
    clean = [r for r in pop if r.get("cik") and not r.get("is_spac")
             and not r.get("is_unit")]
    if clean:
        cc = sum(1 for r in clean if r.get("offer_price") and r.get("first_day_close"))
        cr = sum(1 for r in clean if r.get("offer_price") and r.get("range_low"))
        print(f"  --> CLEAN operating IPOs: {len(clean)} rows | "
              f"CORE {cc/len(clean)*100:.0f}% | offer+range {cr/len(clean)*100:.0f}%")
    return core / len(pop)


def main(argv=None):
    force_utf8()
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--n", type=int, default=10)
    args = p.parse_args(argv)

    ec = EdgarClient()
    dom = _draw_domestic(args.seed, args.n)
    log.info("assembling %d domestic ...", len(dom))
    dom_rows = [build_row(ec, s) for s in dom]

    for_seeds = _diverse_foreign(ec, args.seed, args.n)
    log.info("assembling %d foreign ...", len(for_seeds))
    for_rows = [build_row(ec, s) for s in for_seeds]

    _scorecard(dom_rows, "Cohort A (domestic, Ritter = all real IPOs)", False)
    _scorecard(for_rows, "Cohort B (foreign F-1)", True)

    # print the failing rows for triage
    print("\n----- rows needing triage (offer or close missing) -----")
    for r in dom_rows + for_rows:
        if not (r.get("offer_price") and r.get("first_day_close")):
            print(f"  [{r['cohort'][:1]}] {str(r.get('company_name'))[:30]:30s} "
                  f"offer={r.get('offer_price')} close={r.get('first_day_close')} "
                  f":: {r.get('notes')}")


if __name__ == "__main__":
    main()
