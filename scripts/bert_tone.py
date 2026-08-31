"""FinBERT sentence-level tone measures for the Risk Factors corpus.

Transformer upgrade of lm_tone.py: instead of counting dictionary words,
split each risk_text/{cik}.md body into sentences, classify every sentence
with a financial-domain BERT model on the GPU, and aggregate to one row per
CIK. SHORT-flagged extractions are skipped (treated as missing text
downstream, consistent with lm_tone.py / make_analysis.py), so coverage is
identical to risk_tone.csv by construction.

Measures (denominator = scored sentences S):
  bert_neg_share      N_negative / S        primary; sentence-level analogue
                                            of lm_negative_pct
  bert_pos_share      N_positive / S
  bert_neu_share      N_neutral  / S
  bert_net_tone       (N_pos - N_neg) / S   in [-1, 1], Huang-Wang-Yang style
  bert_net_tone_prob  mean_s[p_pos(s) - p_neg(s)]   probability-weighted net
                      tone; preserves cross-sectional variance if the argmax
                      saturates on uniformly cautious risk-factor prose

Default model yiyanghkust/finbert-tone (Huang, Wang & Yang, CAR 2023).
Robustness run: --model ProsusAI/finbert --out data/interim/bert_tone_prosus.csv
Labels are read from model.config.id2label at runtime and lower-cased, never
hardcoded: finbert-tone is {0 Neutral, 1 Positive, 2 Negative} while
ProsusAI/finbert is {0 positive, 1 negative, 2 neutral}.

Usage:
  python scripts/bert_tone.py --split-only            sentence-splitter QA (no torch needed)
  python scripts/bert_tone.py --limit 5 --out data/interim/bert_tone_smoke.csv
  python scripts/bert_tone.py                         full corpus -> data/interim/bert_tone.csv
  python scripts/bert_tone.py --dump-sentences        also write per-sentence labels/probs

Output: one row per CIK + a bert_tone_meta.json sidecar recording model
revision and library versions for the reproducibility appendix.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # project root (scripts/..)
RISK_DIR = ROOT / "risk_text"
DEFAULT_OUT = ROOT / "data" / "interim" / "bert_tone.csv"
DEFAULT_MODEL = "yiyanghkust/finbert-tone"

HEADER_RE = re.compile(r"^---\n.*?\n---\n", re.S)

# --- sentence splitting -------------------------------------------------------
# The extractions have known quirks (see BERT_UPGRADE_GUIDE.md): bullet lists
# flattened to bare lines without terminal punctuation, ALL-CAPS headings,
# paragraph breaks in the middle of sentences, and table rows reduced to
# orphan numbers. The splitter works line-first, then splits punctuation-
# terminated blocks into sentences with abbreviation protection, then filters
# heading/table debris.

TERMINAL_RE = re.compile(r'[.!?]["”’\')\]]*\s*$')
# capture the closing quotes/parens so they can be re-attached to the sentence
# they belong to (re.split keeps captured groups)
CAND_SPLIT = re.compile(r'(?<=[.!?])(["”’\')\]]*)\s+')
# case-sensitive on purpose: "...the court said no. We appealed" must split
ABBREV_END = re.compile(
    r"\b(?:U\.S|U\.K|U\.N|No|Nos|Inc|Corp|Co|Ltd|L\.P|LLC|Dr|Mr|Mrs|Ms|Jr|Sr|"
    r"St|vs|etc|e\.g|i\.e|approx|Sec|Reg|Item|Art|Fig|Rev|Vol)\.$")
SINGLE_INITIAL = re.compile(r"\b[A-Z]\.$")             # "Li S." / enumerations "A."

MIN_WORDS = 5           # drop fragments shorter than this (headings, list stubs)
MAX_ALLCAPS = 0.70      # drop if >70% of letters are uppercase (section headings)
MIN_ALPHA = 0.50        # drop if letters <50% of non-space chars (table debris)
LONG_WORDS = 80         # above this, split on semicolons: colon-introduced
                        # enumerations ("clients may: terminate...; reduce...;")
                        # otherwise glue into one 100-1200-word pseudo-sentence
HEADING_MAX_WORDS = 12  # Title-Case headings at most this long get dropped


def split_lines_to_blocks(body: str) -> list[str]:
    """Join physical lines into logical blocks.

    A block boundary is inserted when a line does NOT end in terminal
    punctuation and the next line starts with a capital/digit (a flattened
    bullet or heading). A line starting lowercase continues the previous line
    even across blank lines (mid-sentence paragraph breaks are common).
    """
    blocks: list[str] = []
    cur = ""
    for ln in body.split("\n"):
        ln = ln.strip()
        if not ln:
            continue                       # blank lines are not boundaries
        if not cur:
            cur = ln
        elif TERMINAL_RE.search(cur):
            cur = cur + " " + ln           # terminated text flows on; regex splits later
        elif ln[0].islower():
            cur = cur + " " + ln           # continuation of a broken sentence
        else:
            blocks.append(cur)             # unterminated + capital start = bullet/heading edge
            cur = ln
    if cur:
        blocks.append(cur)
    return blocks


def split_block_to_sentences(block: str) -> list[str]:
    # CAND_SPLIT captures trailing closers, so split() yields
    # [seg0, closers0, seg1, closers1, ..., segN]; re-attach each closer run
    pieces = CAND_SPLIT.split(block)
    parts = []
    for i in range(0, len(pieces), 2):
        seg = (pieces[i] + (pieces[i + 1] if i + 1 < len(pieces) else "")).strip()
        if seg:
            parts.append(seg)
    sents: list[str] = []
    for part in parts:
        if sents and (ABBREV_END.search(sents[-1])
                      or SINGLE_INITIAL.search(sents[-1])
                      or part[:1].islower()):
            sents[-1] = sents[-1] + " " + part
        else:
            sents.append(part)
    return sents


def keep_sentence(s: str) -> tuple[bool, str]:
    """Return (keep, drop_reason)."""
    words = s.split()
    if len(words) < MIN_WORDS:
        return False, "short"
    compact = s.replace(" ", "")
    letters = sum(c.isalpha() for c in compact)
    if letters < MIN_ALPHA * len(compact):
        return False, "nonalpha"
    upper = sum(c.isupper() for c in s if c.isalpha())
    if upper > MAX_ALLCAPS * letters:
        return False, "allcaps"
    # Title-Case section headings ("Risks Related to Our Business and Industry")
    # carry no terminal punctuation, are short, and are mostly capitalized words
    if (not TERMINAL_RE.search(s) and len(words) <= HEADING_MAX_WORDS
            and sum(1 for w in words if w[:1].isupper()) >= 0.75 * len(words)):
        return False, "heading"
    return True, ""


def split_sentences(body: str, drop_counts: dict | None = None) -> list[str]:
    out = []
    for block in split_lines_to_blocks(body):
        for s in split_block_to_sentences(block):
            units = ([u.strip() for u in s.split(";")]
                     if len(s.split()) > LONG_WORDS else [s])
            for u in units:
                ok, why = keep_sentence(u)
                if ok:
                    out.append(u)
                elif drop_counts is not None:
                    drop_counts[why] = drop_counts.get(why, 0) + 1
    return out


def load_docs(limit: int | None = None):
    """Yield (cik, sentences) for every non-SHORT extraction."""
    files = sorted(RISK_DIR.glob("*.md"))
    if limit is not None:
        files = files[:limit]
    drop_counts: dict[str, int] = {}
    docs = []
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        if "short_flag: true" in text[:600]:
            continue                       # parse anomalies -> missing, as in lm_tone.py
        body = HEADER_RE.sub("", text, count=1)
        sents = split_sentences(body, drop_counts)
        docs.append((p.stem, sents))
    return docs, drop_counts


# --- modes --------------------------------------------------------------------

def run_split_only(args):
    t0 = time.time()
    docs, drops = load_docs(args.limit)
    n_sent = sum(len(s) for _, s in docs)
    wps = [len(s.split()) for _, sl in docs for s in sl]
    wps.sort()
    empty = [cik for cik, sl in docs if not sl]
    print(f"docs: {len(docs)} (short-flagged skipped) | sentences kept: {n_sent:,}")
    print(f"dropped fragments: {drops}")
    if wps:
        print(f"words/sentence: mean {sum(wps)/len(wps):.1f} "
              f"median {wps[len(wps)//2]} p95 {wps[int(.95*len(wps))]} max {wps[-1]}")
        spd = sorted(len(sl) for _, sl in docs)
        print(f"sentences/doc: median {spd[len(spd)//2]} "
              f"min {spd[0]} max {spd[-1]}")
    if empty:
        print(f"WARNING: {len(empty)} docs yielded 0 sentences: {empty}")
    print(f"split-only pass in {time.time()-t0:.1f}s")


def run_score(args):
    import numpy as np
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              BertForSequenceClassification, BertTokenizer)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: CUDA not available - running on CPU will take hours, "
              "check the torch install (see BERT_UPGRADE_GUIDE.md)")

    print(f"loading {args.model} ...")
    # yiyanghkust/finbert-tone's config.json predates the `model_type` key, so
    # transformers v5's Auto* dispatch cannot resolve it and raises
    # "Unrecognized model ... should have a `model_type` key". ProsusAI/finbert
    # has the key and still loads through Auto*. Both checkpoints are BERT
    # WordPiece + BertForSequenceClassification, so fall back to the explicit
    # BERT classes; verified on ProsusAI/finbert to produce token ids identical
    # to the Auto* path, with every special token resolving to a real vocab id.
    try:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(args.model)
    except ValueError:
        tok = BertTokenizer.from_pretrained(args.model)
        model = BertForSequenceClassification.from_pretrained(args.model)
    model.to(device).eval()

    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    if set(id2label.values()) != {"negative", "positive", "neutral"}:
        sys.exit(f"unexpected label set {model.config.id2label} - this script "
                 f"expects a 3-class positive/negative/neutral model")
    # column order of the local prob matrix: 0 neg, 1 pos, 2 neu
    col_for = {"negative": 0, "positive": 1, "neutral": 2}
    perm = np.array([col_for[id2label[j]] for j in range(3)])
    print(f"device: {device} | id2label: {model.config.id2label}")

    docs, drops = load_docs(args.limit)
    all_sents: list[str] = []
    spans: list[tuple[str, int, int]] = []      # (cik, start, end) into all_sents
    for cik, sl in docs:
        spans.append((cik, len(all_sents), len(all_sents) + len(sl)))
        all_sents.extend(sl)
    n = len(all_sents)
    print(f"docs: {len(docs)} | sentences: {n:,} | dropped fragments: {drops}")

    # longest-first batching: near-uniform padding per batch, and any OOM
    # surfaces in the first batches instead of an hour in
    order = sorted(range(n), key=lambda i: -len(all_sents[i]))
    probs = np.zeros((n, 3), dtype=np.float64)
    t0 = time.time()
    done = 0
    for start in range(0, n, args.batch_size):
        idx = np.array(order[start:start + args.batch_size])
        batch = [all_sents[i] for i in idx]
        enc = tok(batch, padding=True, truncation=True, max_length=512,
                  return_tensors="pt").to(device)
        with torch.inference_mode():
            if device == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**enc).logits
            else:
                logits = model(**enc).logits
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        probs[idx[:, None], perm[None, :]] = p
        done += len(idx)
        elapsed = time.time() - t0
        if elapsed > 1 and (start // args.batch_size % 50 == 0 or done == n):
            rate = done / elapsed
            eta = (n - done) / max(rate, 1e-9)
            print(f"\r  {done:>9,}/{n:,} sentences  {rate:,.0f}/s  eta {eta/60:.1f} min",
                  end="", flush=True)
    assert done == n, f"scored {done} of {n} sentences - batching bug"
    print(f"\nscored {n:,} sentences in {(time.time()-t0)/60:.1f} min")

    labels = probs.argmax(axis=1)                       # 0 neg, 1 pos, 2 neu
    rows = []
    for cik, a, b in spans:
        S = b - a
        if S == 0:
            continue                                    # -> missing downstream
        lab = labels[a:b]
        neg = int((lab == 0).sum()); pos = int((lab == 1).sum()); neu = int((lab == 2).sum())
        rows.append({
            "cik": cik, "n_sent_scored": S,
            "bert_neg_n": neg, "bert_pos_n": pos, "bert_neu_n": neu,
            "bert_neg_share": neg / S, "bert_pos_share": pos / S,
            "bert_neu_share": neu / S,
            "bert_net_tone": (pos - neg) / S,
            "bert_net_tone_prob": float((probs[a:b, 1] - probs[a:b, 0]).mean()),
        })

    if not rows:
        sys.exit("no documents scored - check risk_text path / --limit")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} documents -> {out}")

    if args.dump_sentences:
        dump = out.with_name(out.stem + "_sentences.csv")
        lab_name = {0: "negative", 1: "positive", 2: "neutral"}
        with open(dump, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["cik", "idx", "label", "p_neg", "p_pos", "p_neu", "text"])
            for cik, a, b in spans:
                for i in range(a, b):
                    w.writerow([cik, i - a, lab_name[int(labels[i])],
                                f"{probs[i,0]:.4f}", f"{probs[i,1]:.4f}",
                                f"{probs[i,2]:.4f}", all_sents[i][:240]])
        print(f"wrote per-sentence dump -> {dump}")

    import transformers
    meta = {
        "model": args.model,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "id2label": {str(k): v for k, v in model.config.id2label.items()},
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "device": device,
        "batch_size": args.batch_size,
        "n_docs": len(rows), "n_sentences": n,
        "splitter": {"min_words": MIN_WORDS, "max_allcaps": MAX_ALLCAPS,
                     "min_alpha": MIN_ALPHA, "dropped": drops},
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    meta_path = out.with_name(out.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote run metadata -> {meta_path}")

    # quick distribution check, mirroring lm_tone.py
    import statistics as st
    for c in ("bert_neg_share", "bert_neu_share", "bert_net_tone_prob"):
        v = sorted(r[c] for r in rows)
        print(f"  {c}: median {st.median(v):.4f} "
              f"p10 {v[len(v)//10]:.4f} p90 {v[9*len(v)//10]:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None,
                    help="score only the first N files (smoke test)")
    ap.add_argument("--split-only", action="store_true",
                    help="run and report the sentence splitter only (no torch)")
    ap.add_argument("--dump-sentences", action="store_true",
                    help="also write per-sentence labels/probs next to --out")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be >= 1")
    if args.split_only:
        run_split_only(args)
    else:
        run_score(args)


if __name__ == "__main__":
    main()
