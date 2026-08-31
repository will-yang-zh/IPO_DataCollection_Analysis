"""Phase 3 acceptance checks for the FinBERT tone upgrade (BERT_UPGRADE_PROMPT.md
Gate 3). Read-only: verifies the two scored corpora against risk_tone.csv and
against each other, and reports the numbers the build log and results memo cite.

Checks (all six items of Gate 3):
  1. row counts == 1,126 and CIK sets identical to risk_tone.csv (both ways)
  2. corpus sentence-label distribution (neutral > negative > positive)
  3. corr(bert_neg_share, lm_negative_pct) within [0.15, 0.90]
  4. cross-scorer r_prosus = corr(finbert-tone neg share, ProsusAI neg share)
  5. non-null model_revision in both *_meta.json sidecars
  6. the 10 most-negative / 10 most-positive sentences from the per-sentence dump

Usage: python scripts/bert_qa_gate3.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"

TONE = INTERIM / "bert_tone.csv"
PROSUS = INTERIM / "bert_tone_prosus.csv"
LM = INTERIM / "risk_tone.csv"
DUMP = INTERIM / "bert_tone_sentences.csv"

CORR_LO, CORR_HI = 0.15, 0.90          # Gate 3.3 acceptance band
verdicts: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    verdicts.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


def read(p: Path) -> pd.DataFrame:
    d = pd.read_csv(p, dtype={"cik": str})
    d["cik"] = d["cik"].str.strip().str.zfill(10)
    return d


def main() -> None:
    bert, prosus, lm = read(TONE), read(PROSUS), read(LM)

    # --- 3.1 coverage ---------------------------------------------------------
    print("\n=== 3.1 coverage")
    print(f"  rows: bert_tone {len(bert)} | bert_tone_prosus {len(prosus)} | risk_tone {len(lm)}")
    check("bert_tone.csv has 1,126 rows", len(bert) == 1126)
    check("bert_tone_prosus.csv has 1,126 rows", len(prosus) == 1126)
    for nm, d in (("bert_tone", bert), ("bert_tone_prosus", prosus)):
        miss = set(lm.cik) - set(d.cik)
        extra = set(d.cik) - set(lm.cik)
        print(f"  {nm}: in risk_tone not here = {len(miss)}, here not in risk_tone = {len(extra)}")
        check(f"{nm} CIK set == risk_tone CIK set", not miss and not extra)
    check("no duplicate CIKs in bert_tone", bert.cik.is_unique)

    # --- 3.2 corpus label distribution ----------------------------------------
    print("\n=== 3.2 corpus sentence-label distribution")
    freqs: dict[str, dict[str, float]] = {}
    for nm, d in (("finbert-tone", bert), ("ProsusAI", prosus)):
        n = int(d.n_sent_scored.sum())
        cnt = {k: int(d[f"bert_{k}_n"].sum()) for k in ("neg", "pos", "neu")}
        f = {k: v / n for k, v in cnt.items()}
        freqs[nm] = {"n_sentences": n, **{f"{k}_n": cnt[k] for k in cnt},
                     **{f"{k}_share": f[k] for k in f}}
        print(f"  {nm}: S={n:,} | negative {cnt['neg']:,} ({f['neg']:.4f}) "
              f"| neutral {cnt['neu']:,} ({f['neu']:.4f}) "
              f"| positive {cnt['pos']:,} ({f['pos']:.4f})")
        check(f"{nm}: neutral largest, negative second, positive smallest",
              f["neu"] > f["neg"] > f["pos"])

    # --- 3.3 convergent correlation with LM -----------------------------------
    print("\n=== 3.3 corr(bert_neg_share, lm_negative_pct)")
    m = bert.merge(lm, on="cik", how="inner", validate="one_to_one")
    print(f"  merged rows: {len(m)}")
    r_lm = float(m.bert_neg_share.corr(m.lm_negative_pct))
    print(f"  r = {r_lm:.4f}   (Gate band [{CORR_LO}, {CORR_HI}]; guide prior 0.30-0.60)")
    for c in ("lm_net_tone", "lm_uncertainty_pct", "lm_positive_pct"):
        if c in m.columns:
            print(f"    aux: corr(bert_neg_share, {c}) = {m.bert_neg_share.corr(m[c]):.4f}")
    print(f"    aux: corr(bert_net_tone, lm_net_tone) = {m.bert_net_tone.corr(m.lm_net_tone):.4f}")
    check(f"r in [{CORR_LO}, {CORR_HI}]", CORR_LO <= r_lm <= CORR_HI)
    if not (0.30 <= r_lm <= 0.60):
        print("  NOTE: r falls outside the guide's stated 0.30-0.60 prior -> the memo "
              "must discuss this explicitly (Gate 3.3).")

    # --- 3.4 cross-scorer ------------------------------------------------------
    print("\n=== 3.4 cross-scorer agreement")
    x = bert.merge(prosus, on="cik", suffixes=("", "_pr"), validate="one_to_one")
    r_prosus = float(x.bert_neg_share.corr(x.bert_neg_share_pr))
    print(f"  r_prosus = corr(finbert-tone neg share, ProsusAI neg share) = {r_prosus:.4f}")
    print(f"    aux: corr(net_tone)      = {x.bert_net_tone.corr(x.bert_net_tone_pr):.4f}")
    print(f"    aux: corr(net_tone_prob) = {x.bert_net_tone_prob.corr(x.bert_net_tone_prob_pr):.4f}")
    rule = ("no regression needed, memo footnote" if r_prosus >= 0.8 else
            "ONE extra M1 row for prosus_neg_share_z" if r_prosus >= 0.5 else
            "STOP AND REPORT before further estimation")
    print(f"  Phase 6.4f consequence: {rule}")
    check("r_prosus >= 0.5 (else Phase 6.4f says stop)", r_prosus >= 0.5)

    # --- 3.5 meta sidecars -----------------------------------------------------
    print("\n=== 3.5 model revisions")
    revs = {}
    for p in (INTERIM / "bert_tone_meta.json", INTERIM / "bert_tone_prosus_meta.json"):
        meta = json.loads(p.read_text(encoding="utf-8"))
        revs[meta["model"]] = meta.get("model_revision")
        print(f"  {p.name}: model={meta['model']} revision={meta.get('model_revision')} "
              f"| transformers={meta['transformers']} torch={meta['torch']} "
              f"device={meta['device']} batch={meta['batch_size']} "
              f"n_sent={meta['n_sentences']:,} id2label={meta['id2label']}")
        check(f"{p.name} has non-null model_revision", bool(meta.get("model_revision")))

    # --- 3.6 face validity of extreme sentences --------------------------------
    print("\n=== 3.6 extreme sentences (from bert_tone_sentences.csv)")
    dump = pd.read_csv(DUMP, dtype={"cik": str})
    print(f"  dump rows: {len(dump):,}")
    check("dump row count == 913,760", len(dump) == 913760)
    for col, lab in (("p_neg", "MOST NEGATIVE"), ("p_pos", "MOST POSITIVE")):
        print(f"\n  --- 10 {lab} (by {col}) ---")
        top = dump.nlargest(10, col)
        for i, (_, r) in enumerate(top.iterrows(), 1):
            print(f"   {i:2d}. [{col}={r[col]:.4f} label={r['label']}] cik={r['cik']} :: {r['text']}")

    # --- summary ---------------------------------------------------------------
    print("\n=== GATE 3 SUMMARY")
    for nm, ok in verdicts:
        print(f"  {'PASS' if ok else 'FAIL':4}  {nm}")
    allok = all(ok for _, ok in verdicts)
    print(f"\nGATE 3 (items 1-5 automated; item 6 needs a human face-validity read): "
          f"{'PASS' if allok else 'FAIL'}")
    print(f"\nRECORD: r_lm={r_lm:.4f} r_prosus={r_prosus:.4f} revisions={revs}")
    print(f"RECORD: corpus freqs = {json.dumps(freqs)}")


if __name__ == "__main__":
    main()
