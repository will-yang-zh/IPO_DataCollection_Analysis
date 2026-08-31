"""Prepare the 100-sentence hand-validation sample (BERT_UPGRADE_PROMPT.md Phase 7).

HUMAN LABELS ARE PENDING. This script only PREPARES the sample; it produces no
validation statistic. Nothing here is evidence about FinBERT's accuracy until
the author fills in `human_label`.

Procedure (seeded and deterministic - reruns produce byte-identical files):
  1. Rebuild the FULL sentence texts by re-running bert_tone.py's splitter
     (`load_docs`, torch-free) and indexing by (cik, within-doc idx). The
     per-sentence dump truncates `text` at 240 chars, so it is used ONLY for
     predicted labels/probabilities, never for the text the author labels.
  2. Stratify BY PREDICTED LABEL over the full scored population (already
     >= 5 words by construction, so no extra length filter): 34 negative,
     33 neutral, 33 positive, drawn with numpy.random.default_rng(20260804)
     in the fixed stratum order negative -> neutral -> positive.
  3. Shuffle the 100 rows with the same RNG after drawing, then assign
     sample_id 1-100 in shuffled order, so the predicted label cannot be
     recovered from row position.
  4. reports/validation_sample.csv  -> sample_id, cik, text, human_label (empty)
     and nothing else. This is the file the author labels, blind.
  5. reports/validation_key.csv     -> everything else, keyed on sample_id:
     FinBERT predicted label + probabilities, an LM dictionary label computed on
     the FULL sentence text with lm_tone.py's exact convention, the corpus
     predicted-label frequencies, and (if inputs/validation_llm_prelabels.csv
     exists) an `llm_prelabel` column that is machine-generated, NOT human.

STATISTICAL HONESTY (repeat this in the memo): because the strata are balanced
on the model's OWN predictions, pooled agreement on this sample estimates
per-predicted-class PRECISION, not corpus accuracy. The eventual analysis must
report the confusion matrix per stratum and reweight strata to the recorded
corpus predicted-label frequencies to get a corpus-level accuracy; the LM
comparison is conditioned on FinBERT's predictions, not a free-standing contest.

Usage: python scripts/make_validation_sample.py
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bert_tone import load_docs                      # torch-free splitter

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"
REP = ROOT / "reports"; REP.mkdir(exist_ok=True)

DUMP = INTERIM / "bert_tone_sentences.csv"
TONE = INTERIM / "bert_tone.csv"
LM_DICT = ROOT / "inputs" / "lm_dict.csv"
PRELABELS = ROOT / "inputs" / "validation_llm_prelabels.csv"

SAMPLE_OUT = REP / "validation_sample.csv"
KEY_OUT = REP / "validation_key.csv"

SEED = 20260804
STRATA = [("negative", 34), ("neutral", 33), ("positive", 33)]   # fixed draw order

TOKEN_RE = re.compile(r"[A-Za-z]+")                  # lm_tone.py convention


def lm_sets():
    """Master vocabulary + Negative/Positive category sets, exactly as lm_tone.py."""
    master, neg, pos = set(), set(), set()
    with open(LM_DICT, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            w = row["Word"].upper()
            master.add(w)
            if row["Negative"].strip() not in ("0", ""):
                neg.add(w)
            if row["Positive"].strip() not in ("0", ""):
                pos.add(w)
    return master, neg, pos


def lm_label(text: str, master: set, neg: set, pos: set):
    """LM dictionary sentence label on the FULL sentence text.

    Tokenise with lm_tone.py's TOKEN_RE, uppercase, count only tokens present in
    the Master Dictionary, score against the Negative and Positive category sets.
    Label = negative if neg > pos, positive if pos > neg, neutral if equal
    (including the 0-0 case, which is the common outcome for short sentences).
    """
    toks = [t.upper() for t in TOKEN_RE.findall(text)]
    in_lm = [t for t in toks if t in master]
    n = sum(1 for t in in_lm if t in neg)
    p = sum(1 for t in in_lm if t in pos)
    lab = "negative" if n > p else "positive" if p > n else "neutral"
    return lab, n, p, len(in_lm), len(toks)


def main() -> None:
    # --- 1. full sentence texts, rebuilt deterministically --------------------
    docs, _ = load_docs()
    sents = {cik: sl for cik, sl in docs}
    print(f"splitter: {len(docs)} docs | {sum(len(s) for s in sents.values()):,} sentences")

    dump = pd.read_csv(DUMP, dtype={"cik": str})
    dump["cik"] = dump["cik"].str.strip().str.zfill(10)
    print(f"dump    : {len(dump):,} scored sentences")
    assert len(dump) == sum(len(s) for s in sents.values()), \
        "splitter output and dump disagree - the dump is stale, re-run bert_tone.py"

    # --- corpus predicted-label frequencies (Gate 3.2) -----------------------
    tone = pd.read_csv(TONE, dtype={"cik": str})
    S = int(tone.n_sent_scored.sum())
    corpus_freq = {"negative": int(tone.bert_neg_n.sum()) / S,
                   "neutral": int(tone.bert_neu_n.sum()) / S,
                   "positive": int(tone.bert_pos_n.sum()) / S}
    print("corpus predicted-label frequencies: "
          + ", ".join(f"{k} {v:.5f}" for k, v in corpus_freq.items()))

    # --- 2. stratified draw by PREDICTED label -------------------------------
    rng = np.random.default_rng(SEED)
    picks = []
    for lab, k in STRATA:                      # fixed order: negative, neutral, positive
        pool = dump.index[dump.label == lab].to_numpy()
        take = rng.choice(pool, size=k, replace=False)
        picks.append(dump.loc[take])
        print(f"stratum {lab:<9} pool {len(pool):>7,} -> drew {k}")
    sample = pd.concat(picks, ignore_index=True)
    assert len(sample) == 100

    # --- 3. shuffle, then number in shuffled order ---------------------------
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "sample_id", np.arange(1, len(sample) + 1))

    # --- full text lookup, with a hard no-truncation check -------------------
    full, trunc = [], 0
    for _, r in sample.iterrows():
        t = sents[r["cik"]][int(r["idx"])]
        full.append(t)
        if t[:240] != str(r["text"]):
            trunc += 1
    sample["full_text"] = full
    assert trunc == 0, f"{trunc} sentences do not match the dump's 240-char prefix"
    print(f"full-text reconstruction: 100/100 match the dump prefix; "
          f"{sum(len(t) > 240 for t in full)} were truncated in the dump "
          f"(max len {max(len(t) for t in full)} chars)")

    # --- 4. the sample file the author labels, blind -------------------------
    out = pd.DataFrame({"sample_id": sample.sample_id, "cik": sample.cik,
                        "text": sample.full_text, "human_label": ""})
    out.to_csv(SAMPLE_OUT, index=False)
    print(f"wrote {SAMPLE_OUT}  ({len(out)} rows, columns {list(out.columns)})")

    # --- 5. the key file -----------------------------------------------------
    master, neg, pos = lm_sets()
    lm_rows = [lm_label(t, master, neg, pos) for t in sample.full_text]
    key = pd.DataFrame({
        "sample_id": sample.sample_id,
        "cik": sample.cik,
        "sent_idx": sample.idx,
        "finbert_pred": sample.label,
        "p_neg": sample.p_neg, "p_pos": sample.p_pos, "p_neu": sample.p_neu,
        "lm_label": [r[0] for r in lm_rows],
        "lm_neg_words": [r[1] for r in lm_rows],
        "lm_pos_words": [r[2] for r in lm_rows],
        "lm_dict_tokens": [r[3] for r in lm_rows],
        "n_tokens": [r[4] for r in lm_rows],
        "n_chars": [len(t) for t in sample.full_text],
        "corpus_freq_negative": corpus_freq["negative"],
        "corpus_freq_neutral": corpus_freq["neutral"],
        "corpus_freq_positive": corpus_freq["positive"],
    })

    if PRELABELS.exists():
        pre = pd.read_csv(PRELABELS, dtype={"cik": str})
        pre["cik"] = pre["cik"].str.strip().str.zfill(10)
        key = key.merge(pre[["cik", "sent_idx", "llm_prelabel"]],
                        on=["cik", "sent_idx"], how="left")
        n = int(key.llm_prelabel.notna().sum())
        print(f"merged llm_prelabel for {n}/100 rows from {PRELABELS.name} "
              f"(MACHINE-GENERATED, not human validation)")
    else:
        print(f"{PRELABELS.name} not found - llm_prelabel column omitted")

    key.to_csv(KEY_OUT, index=False)
    print(f"wrote {KEY_OUT}  ({len(key)} rows, {len(key.columns)} columns)")

    # --- provenance summary --------------------------------------------------
    print("\nstratum counts (from key):")
    print(key.finbert_pred.value_counts().reindex([s for s, _ in STRATA]).to_string())
    print("\nLM label distribution on the same 100 sentences "
          "(conditioned on FinBERT's predictions, NOT a free-standing accuracy):")
    print(key.lm_label.value_counts().to_string())
    print("\nHUMAN LABELS PENDING: reports/validation_sample.csv has an empty "
          "human_label column.\nPooled agreement on this sample estimates "
          "per-predicted-class PRECISION, not corpus\naccuracy - reweight strata "
          "to the corpus frequencies above before quoting accuracy.")


if __name__ == "__main__":
    main()
