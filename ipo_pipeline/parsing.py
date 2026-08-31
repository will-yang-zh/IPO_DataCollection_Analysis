"""Parse IPO economics from prospectus cover pages.

These fields have semi-standard phrasing but vary across decades and law firms,
so every field is attacked with an ordered list of patterns. Each parser
returns (value, pattern_label) where pattern_label records which regex hit
(useful for auditing) or (None, None) on failure.
"""
from __future__ import annotations

import re
from bs4 import BeautifulSoup

from .utils import to_number, money_with_scale

_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "twenty": 20, "forty": 40,
}

# a dollar amount like $12.00 or 12.50. The leading (?<![\d.]) stops the price
# from starting mid-number (so "$3.8927 per share" can't yield "927").
_PRICE = r"(?<![\d.])\$?\s*(\d{1,3}(?:\.\d{1,2})?)"
_BIGNUM = r"(\d[\d,]{2,})"            # share counts: 12,345,678
_SCALE = r"(?:\s*(thousand|million|billion))?"
# allow "per share", "per common/ordinary share", "per Class A share", "per ADS",
# "per Unit" (unit IPOs)
_PER = r"per\s+(?:common\s+|ordinary\s+|Class\s+\w+\s+)?(?:ADS|[Ss]hare|[Uu]nit)"
# the security noun after a share count: ADSs / (common|ordinary|Class A) shares
_SHARES = (r"(?:ADSs?|American Depositary Shares|"
           r"(?:common |ordinary |Class\s+\w+\s+)*shares?"
           r"(?:\s+of\s+(?:our\s+)?(?:common|ordinary)\s+stock)?)")

# Phrases that precede a dollar figure that is NOT the offer price.
_NOT_OFFER = re.compile(r"par value|stated value|nominal value|liquidation|"
                        r"par\s*\$|per depositary|aggregate of|exercise price|"
                        r"weighted average|conversion price|purchase price|"
                        r"fair value|exercise of", re.I)
# plausible IPO price band (SPACs price at $10; ADSs can run high)
_PMIN, _PMAX = 1.0, 1000.0

# commodity / per-unit-of-product phrasing that is never a share price range
_COMMODITY_UNIT = re.compile(
    r"per\s+(?:metric\s+ton|tonne|ton|barrel|bbl|boe|mcf|mmbtu|mwh|kwh|"
    r"gallon|kilogram|kg|pound|lb|ounce|gram|square|acre)", re.I)


def _price_ok(m, text, lo=_PMIN, hi=_PMAX) -> bool:
    """A price match is valid only if its value is plausible and it is not
    immediately preceded by a par-value / liquidation phrase."""
    v = to_number(m.group(1))
    if v is None or not (lo <= v <= hi):
        return False
    pre = text[max(0, m.start() - 35):m.start()]
    return not _NOT_OFFER.search(pre)


_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
# CP1252 punctuation (smart quotes, bullets, dashes) that EDGAR HTML often
# leaves as raw 0x80-0x9F bytes; collapse them to plain ASCII so regexes work.
_CP1252 = {**dict.fromkeys(range(0x80, 0xA0), " "),
           0x91: "'", 0x92: "'", 0x93: '"', 0x94: '"', 0x96: "-", 0x97: "-"}


def html_to_text(raw: bytes) -> str:
    """Visible text, whitespace-collapsed. Cover pages live in the first ~30k.

    Many prospectuses pepper numbers with zero-width spaces (U+200B) and
    non-breaking spaces, e.g. "$2<zwsp>9.<zwsp>00", which Python's \\s does not
    collapse -- so we strip those first or every price/share regex silently
    fails on that filing.
    """
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    txt = soup.get_text(" ")
    txt = txt.translate(_ZERO_WIDTH).translate(_CP1252).replace("\xa0", " ")
    return re.sub(r"\s+", " ", txt).strip()


# --- unit (per share vs per ADS) ------------------------------------------
def detect_ads(text: str):
    """Return (is_ads: bool, ads_ratio: float|None, note:str).

    Requires real ADS evidence on the cover (the phrase "American Depositary"
    or several ADS mentions), so a stray "ADS" in boilerplate does not flip an
    ordinary-share / unit IPO into an ADS one.
    """
    head = text[:8000]
    has_phrase = bool(re.search(r"American Depositary (?:Shares|Receipts|Share)", head, re.I))
    n_ads = len(re.findall(r"\bADS(?:s|es)?\b", head))
    is_ads = has_phrase or n_ads >= 3
    if not is_ads:
        return False, None, ""
    ratio, note = None, "offer price is per ADS"
    # "Each ADS represents <n|word> ordinary/common share(s)"
    m = re.search(r"[Ee]ach ADS represents\s+(\d+(?:\.\d+)?|[a-z]+)\s+"
                  r"(?:of\s+)?(?:its\s+)?(?:one\s+)?(?:ordinary|common|class\s+\w+)\s+shares?",
                  head)
    if m:
        tok = m.group(1).lower()
        ratio = float(tok) if re.match(r"[\d.]+$", tok) else _NUM_WORDS.get(tok)
    else:
        # "<n> ordinary shares ... represented by each ADS"
        m2 = re.search(r"(\d+(?:\.\d+)?)\s+ordinary shares?,?\s+represented by", head)
        if m2:
            ratio = float(m2.group(1))
    if ratio:
        note += f"; ADS ratio = {ratio} ordinary share(s) per ADS"
    return True, ratio, note


# cover fee table linearizes to three dollar values on the "Per Share" row:
# IPO price, underwriting discount, proceeds-to-company -- and price = disc +
# proceeds. That arithmetic identity makes it a high-confidence offer price even
# when the row label is detached from the number (BKV-style tables).
_FEE_TRIPLET = re.compile(
    r"\$\s*(\d{1,3}(?:\.\d{1,2})?)\s+\$\s*(\d{1,3}(?:\.\d{1,2})?)"
    r"\s+\$\s*(\d{1,3}(?:\.\d{1,2})?)")


def fee_table_price(text: str):
    for m in _FEE_TRIPLET.finditer(text[:150000]):
        a, b, c = (to_number(m.group(i)) for i in (1, 2, 3))
        if not (a and b and c) or a < 1:
            continue
        # a = per-share price; b = underwriting discount (~2-15% of price);
        # c = proceeds to company; and a must equal b + c.
        if abs(a - (b + c)) <= 0.02 and a * 0.02 <= b <= a * 0.15:
            return a
    return None


# --- offer price (final, from 424B) ---------------------------------------
def parse_offer_price(text: str):
    # some covers carry 40k+ of front matter before the offering details
    head = text[:150000]
    # price allowing up to 3 decimals (unit IPOs price at e.g. $4.125)
    p3 = r"(?<![\d.])\$?\s*(\d{1,3}(?:\.\d{1,3})?)"
    patterns = [
        # "...offering price per common share is/will be $10.00" / "of US$7.00"
        (r"initial public offering price[^$\n]{0,55}?\b(?:is|will be|of)\b\s+(?:US)?" + p3,
         "ipo_price_is"),
        # cover table: "Initial public offering price [per share] $ 10.00 $ ..."
        (r"[Ii]nitial public offering price"
         r"(?:\s+per\s+(?:common\s+|ordinary\s+|Class\s+\w+\s+)?(?:share|ADS))?"
         r"(?:\s+to the public)?\s+(?:US)?\$\s*(\d{1,3}(?:\.\d{1,3})?)",
         "ipo_price_table"),
        # "$10.00 per (common) share" / "$68.00 per ADS" / "$4.125 per Unit"
        (r"(?:US)?" + p3 + r"\s+" + _PER, "price_per"),
        # "PRICE $12.00 A SHARE" / "$12.00 a share"
        (r"(?:US)?" + p3 + r"\s+a\s+(?:common\s+|ordinary\s+)?share", "price_a_share"),
        # "public offering price ... is/will be $X"
        (r"public offering price[^$\n]{0,40}?\b(?:is|will be|of)\b\s+(?:US)?" + p3,
         "public_price_is"),
    ]
    # case-insensitive: covers vary wildly in casing ("PRICE $12.00 A SHARE").
    # The par-value / exercise-price / band guards in _price_ok keep this safe.
    for pat, label in patterns:
        for m in re.finditer(pat, head, re.I):
            if _price_ok(m, head):
                return to_number(m.group(1)), label
    # fallback: linearized cover fee table (arithmetic-validated)
    ft = fee_table_price(head)
    if ft:
        return ft, "fee_table_triplet"
    return None, None


# --- initial price range (from first S-1/F-1) -----------------------------
def parse_price_range(text: str):
    head = text[:150000]
    patterns = [
        # "...offering price per ADS will be between US$16.00 and US$18.00"
        (r"offering price[^$\n]{0,60}?between\s+(?:US)?" + _PRICE +
         r"\s+and\s+(?:US)?" + _PRICE, "offering_price_between"),
        (r"between\s+(?:US)?" + _PRICE + r"\s+and\s+(?:US)?" + _PRICE +
         r"\s+" + _PER, "between_x_and_y_per"),
        (r"(?:US)?" + _PRICE + r"\s+(?:and|to)\s+(?:US)?" + _PRICE +
         r"\s+" + _PER, "x_to_y_per"),
        (r"price range of\s+(?:US)?" + _PRICE + r"\s+(?:to|and|-)\s+(?:US)?" + _PRICE,
         "price_range_of"),
        # "...is expected to be between $18 and $20 per share" (per-anchored, so a
        # commodity range like "$27 and $45 per metric ton" cannot match)
        (r"expected to be between\s+(?:US)?" + _PRICE + r"\s+and\s+(?:US)?" + _PRICE +
         r"[^.]{0,15}?" + _PER, "expected_between_per"),
    ]
    for pat, label in patterns:
        for m in re.finditer(pat, head):
            lo, hi = to_number(m.group(1)), to_number(m.group(2))
            if not (lo and hi and lo <= hi and _PMIN <= lo <= _PMAX):
                continue
            pre = head[max(0, m.start() - 35):m.start()]
            if _NOT_OFFER.search(pre):
                continue
            # reject commodity / non-share ranges ("$27 and $45 per metric ton")
            post = head[m.end():m.end() + 25]
            if _COMMODITY_UNIT.search(post):
                continue
            # an IPO price range is narrow; a >1.8x spread is a misparse
            if hi > lo * 1.8:
                continue
            return lo, hi, label
    return None, None, None


# --- gross proceeds --------------------------------------------------------
def parse_gross_proceeds(text: str):
    patterns = [
        (r"gross proceeds (?:to us )?of approximately\s+(?:US)?\$?\s*([\d,.]+)" + _SCALE,
         "gross_proceeds_approx"),
        (r"(?:total )?(?:gross )?proceeds,?\s+before (?:expenses|deducting).*?(?:US)?\$?\s*([\d,.]+)" + _SCALE,
         "proceeds_before_expenses"),
        (r"net proceeds (?:to us )?of approximately\s+(?:US)?\$?\s*([\d,.]+)" + _SCALE,
         "net_proceeds_approx(fallback)"),
    ]
    for pat, label in patterns:
        m = re.search(pat, text, re.I | re.S)
        if m:
            v = money_with_scale(to_number(m.group(1)),
                                 m.group(2) if m.lastindex and m.lastindex >= 2 else None)
            if v and v > 1e5:        # ignore tiny/spurious matches
                return v, label
    return None, None


# --- shares offered --------------------------------------------------------
_HEADLINE_RE = re.compile(
    r"(?<![\d.,$])(\d[\d,]{4,})\s+(?:newly[- ]issued\s+)?"
    r"(?:American Depositary Shares|ADSs?|Ordinary Shares?|"
    r"Shares?(?:\s+of\s+(?:our\s+)?(?:Class\s+\w+\s+)?Common Stock)?|Units?)\b",
    re.I)


def parse_shares_offered(text: str):
    # 1) Cover headline is the most reliable offering-size source, e.g.
    #    "10,800,000 Shares Common Stock" / "320,106,100 American Depositary Shares".
    for m in _HEADLINE_RE.finditer(text[:4000]):
        v = to_number(m.group(1))
        if v and 10000 <= v <= 5e9:
            return v, "headline_count"
    # 2) "We are offering [filler] <N> shares" - filler is word-ish (no digits),
    #    so "offering to sell, ... shares" (no number) won't false-match.
    head = text[:40000]
    patterns = [
        (r"[Ww]e are offering(?:[A-Za-z, ]{0,45}?\s)?" + _BIGNUM + r"\s+" + _SHARES,
         "we_are_offering"),
        (r"offering(?:\s+a total of)?\s+" + _BIGNUM + r"\s+" + _SHARES +
         r"(?:\s+of\s+(?:our\s+)?(?:Class\s+\w+\s+)?common stock|\s+of\s+our\s+ordinary)",
         "offering_n_shares"),
    ]
    for pat, label in patterns:
        for m in re.finditer(pat, head):
            v = to_number(m.group(1))
            if v and v >= 10000:
                return v, label
    return None, None


# --- shares outstanding after the offering --------------------------------
def parse_shares_outstanding(text: str):
    patterns = [
        (_BIGNUM + r"\s+" + _SHARES + r"(?:[^.]{0,60}?)"
                   r"(?:will be |to be )?outstanding (?:immediately )?after (?:this|the) offering",
         "n_outstanding_after"),
        # "(immediately) after (this/the) offering, we will have 57,361,614
        #  common shares (issued and) outstanding"
        (r"(?:immediately )?after (?:this|the) offering,?\s+(?:we will have|there will be|"
         r"we expect to have)\s+" + _BIGNUM + r"\s+" + _SHARES +
         r"[^.]{0,30}?outstanding", "after_offering_n_outstanding"),
        (r"(?:shares|ADSs?) (?:to be |will be )?outstanding (?:immediately )?after (?:this|the) offering[^.]{0,40}?" + _BIGNUM,
         "outstanding_after_n"),
    ]
    for pat, label in patterns:
        m = re.search(pat, text, re.I | re.S)
        if m:
            v = to_number(m.group(1))
            if v and v >= 1000:
                return v, label
    return None, None


# contexts near an "outstanding" number that mean it is NOT post-offer total
_OUT_BAD = re.compile(r"before (?:this|the) offering|interest on|net loss|"
                      r"over-?allot|additional|prior to (?:this|the) offering|"
                      r"weighted average|fully diluted", re.I)


def parse_shares_outstanding_anchored(text: str):
    """Take the big number sitting next to 'outstanding after the offering',
    rejecting windows that describe pre-offering / over-allotment / financials.
    More precise than free patterns when a cover has many 'outstanding' uses."""
    anchors = [m for m in re.finditer(
        r"(?:to be |will be )?outstanding\s+(?:immediately\s+)?after\s+(?:this|the)\s+offering",
        text, re.I)]
    for a in anchors:
        win = text[max(0, a.start() - 90): a.end() + 90]
        if _OUT_BAD.search(win):
            continue
        nums = [to_number(x) for x in re.findall(r"(?<![\d.,$])(\d[\d,]{5,})", win)]
        nums = [n for n in nums if n and n >= 100000]
        if nums:
            # post-offer total is the largest share count near the phrase
            return max(nums), "anchored_after_offering"
    return None, None


def detect_unit_offering(text: str) -> bool:
    """A unit IPO sells 'Units' (share + warrant), priced per Unit. Common for
    SPACs and small-cap deals; the security type must not be mixed with shares."""
    head = text[:6000]
    return bool(re.search(r"\bper\s+Unit\b", head)
                or re.search(r"(?<![\d.,$])\d[\d,]{4,}\s+Units\b", head))


_LISTING_RE = re.compile(
    r"(?:under the (?:trading )?symbol|trade under the symbol|"
    r"listed under the symbol|ticker symbol|symbol)[^A-Za-z0-9]{0,4}"
    r"([A-Za-z]{1,6}(?:\.[A-Za-z])?)\b", re.I)


def parse_listing_ticker(text: str) -> str | None:
    """Many covers state 'approved for listing on Nasdaq under the symbol "CYBR"'.
    Reliable when SEC ticker files omit the issuer (common for foreign filers).
    Require the captured token to be genuinely upper-case (a real ticker), so a
    lowercase word after 'symbol' is not mistaken for one."""
    for m in _LISTING_RE.finditer(text[:20000]):
        raw = m.group(1)
        if raw.replace(".", "").isupper():
            return raw.upper()
    return None


def detect_spac(text: str) -> bool:
    head = text[:12000]
    return bool(re.search(r"blank check (?:company|corporation)|"
                          r"initial business combination|"
                          r"trust account", head, re.I))


def parse_cover(raw: bytes, *, want_range: bool, want_offer: bool):
    """Parse one filing's HTML once and return all economics it contains.

    want_range  -> this is an initial S-1/F-1 (extract the filing price range)
    want_offer  -> this is a 424B (extract the final offer price + proceeds)
    """
    text = html_to_text(raw)
    is_ads, ads_ratio, ads_note = detect_ads(text)
    out = {
        "is_ads": is_ads, "ads_ratio": ads_ratio, "ads_note": ads_note,
        "is_unit": detect_unit_offering(text), "is_spac": detect_spac(text),
        "listing_ticker": parse_listing_ticker(text),
        "offer_price": None, "offer_price_pat": None,
        "range_low": None, "range_high": None, "range_pat": None,
        "gross_proceeds": None, "gross_proceeds_pat": None,
        "shares_offered": None, "shares_offered_pat": None,
        "shares_outstanding": None, "shares_outstanding_pat": None,
        "text_len": len(text),
    }
    if want_offer:
        out["offer_price"], out["offer_price_pat"] = parse_offer_price(text)
        out["gross_proceeds"], out["gross_proceeds_pat"] = parse_gross_proceeds(text)
    if want_range:
        out["range_low"], out["range_high"], out["range_pat"] = parse_price_range(text)
    # share counts can appear on either document; the 424B is most reliable
    out["shares_offered"], out["shares_offered_pat"] = parse_shares_offered(text)
    # prefer the tightly-anchored post-offer count; fall back to free patterns
    so, sp = parse_shares_outstanding_anchored(text)
    if so is None:
        so, sp = parse_shares_outstanding(text)
    out["shares_outstanding"], out["shares_outstanding_pat"] = so, sp
    return out
