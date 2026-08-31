"""Shared helpers: UTF-8 setup, logging, status tracking, number parsing."""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from datetime import datetime

from . import config


def force_utf8() -> None:
    """Windows consoles default to a legacy code page (gbk/cp1252) and crash on
    bullets/em-dashes in SEC text. Force UTF-8 on stdio."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def get_logger(name: str = "ipo") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    logfile = config.LOG_DIR / f"run_{datetime.now():%Y%m%d}.log"
    fh = logging.FileHandler(logfile, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    logger.addHandler(fh)
    return logger


# --- Status tracking -------------------------------------------------------
class Status:
    """Accumulates per-field outcomes for one issuer row.

    OK   = field was found/computed
    FAIL = we tried and could not get it (network error / not parseable)
    NA   = not applicable for this issuer
    """

    OK, FAIL, NA = "OK", "FAIL", "NA"

    def __init__(self):
        self.fields: dict[str, str] = {}
        self.notes: list[str] = []

    def set(self, field: str, state: str):
        self.fields[field] = state

    def ok(self, field: str):
        self.set(field, self.OK)

    def fail(self, field: str):
        self.set(field, self.FAIL)

    def na(self, field: str):
        self.set(field, self.NA)

    def note(self, msg: str):
        if msg and msg not in self.notes:
            self.notes.append(msg)

    def flags_str(self) -> str:
        return "; ".join(f"{k}={v}" for k, v in self.fields.items())

    def notes_str(self) -> str:
        return " | ".join(self.notes)

    def n_fail(self) -> int:
        return sum(1 for v in self.fields.values() if v == self.FAIL)


# --- Number / date parsing -------------------------------------------------
_MULT = {
    "thousand": 1e3, "thousands": 1e3,
    "million": 1e6, "millions": 1e6,
    "billion": 1e9, "billions": 1e9,
}


def to_number(raw: str | None) -> float | None:
    """Parse '$1,234,567', '8,250', '12.50' -> float. Returns None on failure."""
    if raw is None:
        return None
    s = str(raw).strip().replace(",", "").replace("$", "").replace("US", "")
    s = s.replace("(", "-").replace(")", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group())
    except ValueError:
        return None


def money_with_scale(value: float | None, scale_word: str | None) -> float | None:
    """Apply 'million'/'billion' multiplier if a scale word followed the number."""
    if value is None:
        return None
    if scale_word:
        return value * _MULT.get(scale_word.lower(), 1.0)
    return value


def parse_idx_date(s: str):
    try:
        return datetime.strptime(s.strip(), "%Y-%m-%d").date()
    except Exception:
        return None


def cik10(cik) -> str:
    """Zero-pad a CIK to the 10-digit form used by data.sec.gov submissions."""
    return str(int(cik)).zfill(10)


def safe_div(a, b):
    try:
        if a is None or b in (None, 0):
            return None
        return a / b
    except Exception:
        return None
