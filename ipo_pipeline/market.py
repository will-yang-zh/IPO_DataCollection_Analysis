"""Market data via yfinance: first-day close and S&P 500 pre-IPO controls.

Every download is wrapped: a delisted/renamed/empty ticker returns None with a
reason, never an exception. The ^GSPC series is downloaded once for the whole
study window and reused for all issuers.
"""
from __future__ import annotations

import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from . import config
from .utils import get_logger

log = get_logger()
warnings.filterwarnings("ignore", category=FutureWarning)

_PRICE_CACHE = config.CACHE_DIR / "prices"
_PRICE_CACHE.mkdir(exist_ok=True)
_SP500: pd.DataFrame | None = None


def _import_yf():
    try:
        import yfinance as yf
        return yf
    except Exception as e:                       # pragma: no cover
        log.error("yfinance import failed: %s", e)
        return None


def _to_dt(d):
    if isinstance(d, str):
        return pd.to_datetime(d).normalize()
    return pd.Timestamp(d).normalize()


def _download(ticker: str, start, end) -> pd.DataFrame | None:
    """Cached daily OHLC for one ticker. Returns None if nothing came back."""
    safe = "".join(c if c.isalnum() else "_" for c in ticker)
    cache = _PRICE_CACHE / f"{safe}_{start:%Y%m%d}_{end:%Y%m%d}.csv"
    if cache.exists():
        try:
            df = pd.read_csv(cache, index_col=0, parse_dates=True)
            return df if not df.empty else None
        except Exception:
            pass
    yf = _import_yf()
    if yf is None:
        return None
    try:
        df = yf.download(ticker, start=start, end=end, progress=False,
                         auto_adjust=False, threads=False)
        if df is None or df.empty:
            cache.write_text("")          # cache the miss
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.to_csv(cache)
        return df
    except Exception as e:
        log.warning("yfinance error for %s: %s", ticker, e)
        return None


def _ticker_variants(ticker: str) -> list[str]:
    """Try common listing variants. Ritter often records the *unit* ticker for
    SPAC/unit IPOs (e.g. BLEUU); the tradable symbol may be the common share
    (BLEU) or a dotted/dashed unit (BLEU.U, BLEU-UN)."""
    t = ticker.upper().strip()
    out = [t]
    if t.endswith("U") and len(t) > 1:          # unit ticker -> common
        base = t[:-1]
        out += [base, f"{base}.U", f"{base}-UN", f"{base}-U"]
    out += [t.replace(".", "-"), t.replace("-", ".")]
    seen, uniq = set(), []
    for x in out:
        if x and x not in seen:
            seen.add(x); uniq.append(x)
    return uniq


def first_day_close(ticker: str, ipo_date):
    """Closing price on the IPO date (or first trading day within the window).

    Returns (close: float|None, traded_date: str|None, reason: str).
    Tries ticker listing variants before giving up.
    """
    if not ticker or not isinstance(ticker, str):
        return None, None, "no ticker"
    ipo = _to_dt(ipo_date)
    start = ipo - timedelta(days=2)
    end = ipo + timedelta(days=config.FIRST_DAY_WINDOW)
    for i, cand in enumerate(_ticker_variants(ticker)):
        df = _download(cand, start, end)
        if df is None or df.empty or "Close" not in df.columns:
            continue
        on_or_after = df[df.index >= ipo]
        if on_or_after.empty:
            continue
        row = on_or_after.iloc[0]
        note = "ok" if i == 0 else f"ok (via variant {cand})"
        return float(row["Close"]), on_or_after.index[0].strftime("%Y-%m-%d"), note
    return None, None, "no price data (delisted/renamed?)"


def _load_sp500() -> pd.DataFrame | None:
    global _SP500
    if _SP500 is not None:
        return _SP500
    start = datetime(config.START_YEAR - 1, 1, 1)
    end = datetime(config.END_YEAR + 1, 6, 1)
    df = _download(config.SP500_TICKER, start, end)
    if df is not None and not df.empty:
        df = df.sort_index()
    _SP500 = df
    return _SP500


def sp500_controls(ipo_date):
    """S&P 500 pre-IPO controls relative to the IPO date.

    Returns (pre15_return, pre30_realised_vol_annualised, reason).
    - pre15_return: total return over the 15 trading days before the IPO
    - pre30 vol: std of daily log returns over the 30 trading days before IPO,
      annualised by sqrt(252)
    """
    sp = _load_sp500()
    if sp is None or sp.empty or "Close" not in sp.columns:
        return None, None, "no ^GSPC data"
    ipo = _to_dt(ipo_date)
    before = sp[sp.index < ipo]["Close"].dropna()
    if len(before) < config.PRE_IPO_VOL_DAYS + 1:
        return None, None, "insufficient pre-IPO ^GSPC history"

    ret = None
    win = before.tail(config.PRE_IPO_RETURN_DAYS + 1)
    if len(win) >= config.PRE_IPO_RETURN_DAYS + 1:
        ret = float(win.iloc[-1] / win.iloc[0] - 1.0)

    vol = None
    volwin = before.tail(config.PRE_IPO_VOL_DAYS + 1)
    if len(volwin) >= 2:
        logret = np.log(volwin / volwin.shift(1)).dropna()
        if len(logret) >= 2:
            vol = float(logret.std(ddof=1) * np.sqrt(252))
    return ret, vol, "ok"
