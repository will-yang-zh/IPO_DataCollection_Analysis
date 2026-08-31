"""Assemble one output row per issuer from EDGAR filings + market data.

Filing strategy per issuer:
  * initial filing  = earliest base S-1 / F-1  -> form type, price range
  * price range      = walk the initial filing then its amendments (S-1/A,
                       F-1/A) until a range appears (early filings carry $___
                       placeholders; the range is added by amendment)
  * IPO 424B         = earliest 424B*           -> final offer price, proceeds,
                       share counts
  * market data      = yfinance (first-day close, S&P pre-IPO controls)
Every step is wrapped and recorded in the per-row Status object.
"""
from __future__ import annotations

import re
from datetime import date
from difflib import SequenceMatcher

from .edgar import EdgarClient
from . import parsing, market, config
from .utils import Status, get_logger, cik10, safe_div


def _norm_name(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    # drop corporate-form noise words so "Foo Inc" ~ "Foo Holdings Ltd"
    s = re.sub(r"\b(inc|corp|corporation|company|co|ltd|limited|llc|lp|plc|"
               r"holdings?|group|the|sa|nv|ag|se)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _name_sim(a: str, b: str) -> float:
    na, nb = _norm_name(a), _norm_name(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()

log = get_logger()

OUTPUT_COLUMNS = [
    "cohort", "cik", "company_name", "ticker", "exchange",
    "ipo_date", "first_trade_date", "in_scope", "form_type",
    "offer_price", "price_currency", "price_unit",
    "range_low", "range_high", "range_mid",
    "gross_proceeds", "gross_proceeds_basis",
    "shares_offered", "shares_outstanding_post", "overhang",
    "market_cap_offer", "first_day_close",
    "underpricing", "price_revision",
    "sp500_pre15_return", "sp500_pre30_vol",
    "is_ads", "ads_ratio", "is_unit", "is_spac", "security_type",
    "ritter_post_issue_shares",
    "edgar_accession_initial", "edgar_accession_range", "edgar_accession_424b",
    "filing_doc_url_initial", "filing_doc_url_424b",
    "status_flags", "n_failures", "notes",
]

_INITIAL_FORMS = {"S-1": ("S-1", "S-1/A"), "F-1": ("F-1", "F-1/A")}
_BASE_FORM = {"S-1": "S-1", "F-1": "F-1"}
_424B_FORMS = ("424B1", "424B2", "424B3", "424B4", "424B5", "424B")


def _resolve_cik(ec: EdgarClient, seed: dict, st: Status) -> str | None:
    if seed.get("cik"):
        return cik10(seed["cik"])
    tic = seed.get("ticker")
    if tic:
        rec = ec.resolve_ticker(tic)
        if rec:
            st.note(f"CIK via ticker {tic}")
            return rec["cik"]
    # fall back to full-text search by company name, but only accept a hit whose
    # name is similar enough -- otherwise a loose match silently binds the wrong
    # company (and every downstream field would be wrong).
    name = seed.get("ritter_name")
    if name:
        forms = "S-1" if seed["expected_form"] == "S-1" else "F-1"
        want_tic = (tic or "").upper()
        best, best_sim = None, 0.0
        for hit in ec.search_company(name, forms=forms):
            if not hit.get("cik"):
                continue
            raw = hit.get("name", "")
            # EDGAR display names embed tickers: "Foo Ltd (FOO, FOOW)". A ticker
            # match is a strong, exact signal even when the name was renamed.
            paren = re.search(r"\(([^)]*)\)", raw)
            hit_tickers = set(re.findall(r"[A-Z][A-Z0-9.\-]{1,6}", paren.group(1))) \
                if paren else set()
            if want_tic and want_tic in hit_tickers:
                st.note(f"CIK via name+ticker '{want_tic}' -> {raw}")
                return cik10(hit["cik"])
            clean = re.sub(r"\s*\([^)]*\)", "", raw)   # drop ticker parenthetical
            sim = _name_sim(name, clean)
            if sim > best_sim:
                best, best_sim = hit, sim
        if best and best_sim >= 0.6:
            st.note(f"CIK via name search '{name}' -> {best['name']} (sim={best_sim:.2f})")
            return cik10(best["cik"])
        if best:
            st.note(f"name-search best match '{best['name']}' sim={best_sim:.2f} "
                    f"below threshold - rejected")
    st.fail("cik")
    st.note("could not resolve CIK")
    return None


def _pick_initial(filings: list[dict], base: str) -> dict | None:
    bases = [f for f in filings if f["form"] == base]
    return bases[0] if bases else (filings[0] if filings else None)


def _pick_ipo_424b(ec, cik, b424s):
    """From the IPO-date cluster of 424B filings, return the one whose cover
    yields an offer price. Returns (filing, cover, raw_bytes, url)."""
    if not b424s:
        return None, None, None, None
    try:
        d0 = date.fromisoformat(b424s[0]["filingDate"])
    except Exception:
        d0 = None
    cluster = []
    for f in b424s:
        try:
            d = date.fromisoformat(f["filingDate"])
        except Exception:
            d = None
        if d0 is None or d is None or (d - d0).days <= 45:
            cluster.append(f)
    # Try the IPO-final prospectus forms first: a 424B4/424B1 carries the price,
    # while a same-day 424B3 is often a resale sticker with a placeholder price.
    _pri = {"424B4": 0, "424B1": 1, "424B5": 2, "424B2": 3, "424B3": 4}
    cluster.sort(key=lambda f: _pri.get(f["form"], 5))
    fallback = None
    for f in cluster:
        raw, url = ec.primary_document_html(cik, f["accession"], f["primaryDocument"])
        if not raw:
            continue
        cover = parsing.parse_cover(raw, want_range=False, want_offer=True)
        if fallback is None:
            fallback = (f, cover, raw, url)
        if cover["offer_price"]:
            return f, cover, raw, url
    return fallback if fallback else (b424s[0], None, None, None)


def build_row(ec: EdgarClient, seed: dict) -> dict:
    st = Status()
    row = {c: None for c in OUTPUT_COLUMNS}
    row["cohort"] = seed["cohort"]
    row["company_name"] = seed.get("ritter_name")
    row["ticker"] = seed.get("ticker")
    row["ritter_post_issue_shares"] = seed.get("ritter_post_issue_shares")
    row["price_currency"] = "USD"
    row["price_unit"] = "per share"

    cik = _resolve_cik(ec, seed, st)
    if not cik:
        row["status_flags"] = st.flags_str()
        row["notes"] = st.notes_str()
        row["n_failures"] = st.n_fail()
        return row
    row["cik"] = cik
    st.ok("cik")

    # --- identity: name / ticker / exchange from submissions -------------
    sub = ec.submissions(cik)
    if sub:
        row["company_name"] = sub.get("name") or row["company_name"]
        if not row["ticker"] and sub.get("tickers"):
            row["ticker"] = sub["tickers"][0]
        if sub.get("exchanges"):
            row["exchange"] = sub["exchanges"][0]
    if not row["ticker"]:                       # directory fallback by CIK
        row["ticker"] = ec.ticker_for_cik(cik)
    if not row["exchange"]:
        row["exchange"] = ec.exchange_for_cik(cik)
    st.set("exchange", Status.OK if row["exchange"] else Status.FAIL)

    # --- initial filing + amendments -------------------------------------
    expected = seed["expected_form"]
    initial_forms = _INITIAL_FORMS[expected]
    filings = ec.list_filings(cik, initial_forms)
    initial = _pick_initial(filings, _BASE_FORM[expected])
    if initial:
        row["form_type"] = initial["form"] if initial["form"] in _BASE_FORM.values() \
            else expected
        row["edgar_accession_initial"] = initial["accession"]
        st.ok("initial_filing")
    else:
        row["form_type"] = expected
        st.fail("initial_filing")

    # --- IPO 424B --------------------------------------------------------
    # The IPO prospectus is the earliest 424B, but several 424Bs can share that
    # date (e.g. a 424B3 sticker + the 424B4 that carries the price). Pick, from
    # the IPO-date cluster, the one whose cover actually yields an offer price -
    # without drifting to later follow-on 424B5s.
    b424s = ec.list_filings(cik, _424B_FORMS)
    b424, cover424, raw, url = _pick_ipo_424b(ec, cik, b424s)

    # --- offer price + proceeds + shares from 424B -----------------------
    if b424:
        if cover424:
            row["edgar_accession_424b"] = b424["accession"]
            row["filing_doc_url_424b"] = url
            row["offer_price"] = cover424["offer_price"]
            row["gross_proceeds"] = cover424["gross_proceeds"]
            row["shares_offered"] = cover424["shares_offered"]
            sout = cover424["shares_outstanding"]
            # post-offer outstanding must exceed shares offered; equal/less is a
            # misparse (the parser grabbed the offering size) -> drop it.
            if sout and row["shares_offered"] and sout <= row["shares_offered"]:
                st.note("shares_outstanding<=offered parse rejected")
                sout = None
            row["shares_outstanding_post"] = sout
            row["is_unit"] = cover424.get("is_unit")
            row["is_spac"] = cover424.get("is_spac")
            if not row["ticker"] and cover424.get("listing_ticker"):
                row["ticker"] = cover424["listing_ticker"]
                st.note(f"ticker {row['ticker']} parsed from prospectus cover")
            if cover424["is_ads"]:
                row["is_ads"] = True
                row["ads_ratio"] = cover424["ads_ratio"]
                row["price_unit"] = "per ADS"
                row["security_type"] = "ADS"
                st.note(cover424["ads_note"])
            elif cover424.get("is_unit"):
                row["price_unit"] = "per unit"
                row["security_type"] = "unit"
                st.note("unit offering (share+warrant); offer price is per Unit")
            else:
                row["security_type"] = "ordinary/common"
            if cover424.get("is_spac"):
                st.note("SPAC (blank-check) - typically excluded from underpricing studies")
            st.set("offer_price", Status.OK if row["offer_price"] else Status.FAIL)
            if cover424["gross_proceeds_pat"] and "fallback" in cover424["gross_proceeds_pat"]:
                st.note("gross_proceeds from net-proceeds fallback phrasing")
        else:
            st.fail("offer_price")
            st.note("424B doc fetch failed")
    else:
        st.fail("offer_price")
        st.note("no 424B filing found")

    # --- price range: initial filing, else walk amendments ---------------
    row.update(_extract_range(ec, cik, filings, b424, st))

    # --- gross proceeds fallback: offer x shares offered -----------------
    if row["gross_proceeds"]:
        row["gross_proceeds_basis"] = "parsed"
    elif row["offer_price"] and row["shares_offered"]:
        row["gross_proceeds"] = row["offer_price"] * row["shares_offered"]
        row["gross_proceeds_basis"] = "computed offer x shares_offered"
        st.ok("gross_proceeds")
        st.note("gross_proceeds computed = offer_price * shares_offered")
    else:
        st.fail("gross_proceeds")

    st.set("shares_offered", Status.OK if row["shares_offered"] else Status.FAIL)
    st.set("shares_outstanding_post",
           Status.OK if row["shares_outstanding_post"] else Status.FAIL)

    # --- IPO date + study-window scope ----------------------------------
    # The IPO date is the 424B (pricing) date, NOT the F-1 filing date, so a
    # foreign issuer that filed its F-1 before pricing is dated correctly.
    ipo_dt = _ipo_date(seed, b424)
    row["ipo_date"] = ipo_dt.isoformat() if ipo_dt else None
    if ipo_dt:
        row["in_scope"] = config.START_YEAR <= ipo_dt.year <= config.END_YEAR
        if not row["in_scope"]:
            st.note(f"IPO {ipo_dt.year} outside study window "
                    f"{config.START_YEAR}-{config.END_YEAR}")
    else:
        row["in_scope"] = None
        st.note("no IPO date (no 424B) - likely never completed an IPO")

    # --- market data: first-day close + S&P controls --------------------
    _attach_market(row, st, ipo_dt)

    # --- derived metrics ------------------------------------------------
    _derive(row, st)

    row["status_flags"] = st.flags_str()
    row["notes"] = st.notes_str()
    row["n_failures"] = st.n_fail()
    return row


def _extract_range(ec, cik, filings, b424, st) -> dict:
    """Walk initial filing then amendments (oldest first) for the price range."""
    out = {"range_low": None, "range_high": None,
           "edgar_accession_range": None, "filing_doc_url_initial": None}
    candidates = list(filings)              # base + amendments, oldest first
    for i, f in enumerate(candidates):
        raw, url = ec.primary_document_html(cik, f["accession"], f["primaryDocument"])
        if i == 0:
            out["filing_doc_url_initial"] = url
        if not raw:
            continue
        cov = parsing.parse_cover(raw, want_range=True, want_offer=False)
        if cov["range_low"] and cov["range_high"]:
            out["range_low"] = cov["range_low"]
            out["range_high"] = cov["range_high"]
            out["edgar_accession_range"] = f["accession"]
            st.ok("price_range")
            if f["form"].endswith("/A"):
                st.note(f"price range from amendment {f['form']} (initial had no range)")
            return out
    st.fail("price_range")
    return out


def _ipo_date(seed, b424):
    if seed.get("offer_date") and isinstance(seed["offer_date"], date):
        return seed["offer_date"]
    if b424 and b424.get("filingDate"):
        try:
            return date.fromisoformat(b424["filingDate"])
        except Exception:
            return None
    return None


def _attach_market(row, st, ipo_dt):
    if not ipo_dt:
        st.fail("first_day_close")
        st.fail("sp500_controls")
        st.note("no IPO date -> skipped market data")
        return
    close, traded, reason = market.first_day_close(row["ticker"], ipo_dt)
    row["first_day_close"] = close
    row["first_trade_date"] = traded
    if close:
        st.ok("first_day_close")
    else:
        st.fail("first_day_close")
        st.note(f"first_day_close: {reason}")
        if "delisted" in reason:
            st.note("ticker likely delisted/renamed - flag for manual check")

    r15, vol30, reason2 = market.sp500_controls(ipo_dt)
    row["sp500_pre15_return"] = r15
    row["sp500_pre30_vol"] = vol30
    st.set("sp500_controls", Status.OK if (r15 is not None) else Status.FAIL)
    if r15 is None:
        st.note(f"sp500_controls: {reason2}")


def _derive(row, st):
    lo, hi = row["range_low"], row["range_high"]
    if lo and hi:
        row["range_mid"] = (lo + hi) / 2.0
    op = row["offer_price"]
    # cross-check: an offer wildly outside the filing's own range is almost
    # always a misparse (e.g. a placeholder/resale price). Flag it loudly.
    if op and lo and hi and (op < lo * 0.5 or op > hi * 2):
        st.note(f"offer ${op} far outside filing range ${lo}-${hi} - likely misparse, verify")
    # market cap (in offer-price units: per-ADS x ADS count, or per-share x shares)
    if op and row["shares_outstanding_post"]:
        row["market_cap_offer"] = op * row["shares_outstanding_post"]
        if row["is_ads"]:
            st.note("market_cap in ADS units; shares_outstanding may be ordinary - verify")
    # overhang = retained / offered
    so, sout = row["shares_offered"], row["shares_outstanding_post"]
    if so and sout and sout > so:
        row["overhang"] = (sout - so) / so
        st.ok("overhang")
    else:
        st.set("overhang", Status.OK if (so and sout) else Status.FAIL)
        if so and sout and sout <= so:
            st.note("shares_outstanding <= shares_offered (unit mismatch?) - overhang skipped")
    # underpricing -- but reject implausible closes (recycled tickers/splits
    # give garbage like $11,003 vs a $4 offer); don't fabricate a metric from it.
    if op and row["first_day_close"]:
        ratio = row["first_day_close"] / op
        if 0.2 <= ratio <= 5:
            row["underpricing"] = (row["first_day_close"] - op) / op
            st.ok("underpricing")
        else:
            st.fail("underpricing")
            st.note(f"first_day_close ${row['first_day_close']:.2f} implausible vs "
                    f"offer ${op:.2f} (recycled ticker/split?) - underpricing dropped")
    else:
        st.set("underpricing", Status.OK if op and row["first_day_close"] else Status.FAIL)
    # price revision
    if op and row["range_mid"]:
        row["price_revision"] = (op - row["range_mid"]) / row["range_mid"]
        st.ok("price_revision")
    else:
        st.fail("price_revision")
