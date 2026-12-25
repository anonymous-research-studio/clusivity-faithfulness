#!/usr/bin/env python3
"""Stage 3 numbers added after the run (Dec 22, 2026). Free; no API calls.

The frozen scorer (scripts/13_stage3_score.py, record stage3) is left unchanged. This script reuses its loaders
and adds (1) errors per language for each model and (2) the exploratory per-sentence directions used for the
test pairs (not preregistered in S3.4): for each English sentence, errors among comparable translations
(both contexts one-form), split by direction. An error after the inclusive context excludes the listener;
one after the exclusive context includes them. (3) Post hoc whole-pair bootstrap 95% intervals per model,
the method and seed of the test pairs' intervals (x_reasoning_score.pair_ci), kept unrounded here.

usage: scripts/14_stage3_extra.py [--stage main]     writes results/stage3/extra.json
"""
import argparse
import importlib.util
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("s3", ROOT / "scripts/13_stage3_score.py")
S3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S3)
sys.path.insert(0, str(ROOT / "scripts"))
from x_reasoning_score import pair_ci  # noqa: E402
ONE = ("same", "opposite")


def pair_bootstrap(lab, b=2000, seed=20261211):
    """Same resampling as x_reasoning_score.pair_ci (whole English pairs), without its 4-decimal rounding.
    Returns None when every resampled rate is zero (no interval is shown, as for the test pairs)."""
    by_pair = {}
    for (pair, cue, lang), v in lab.items():
        by_pair.setdefault(pair, []).append(v)
    keys = sorted(by_pair)
    rng = random.Random(seed)
    vals = []
    for _ in range(b):
        c = Counter(v for k in (rng.choice(keys) for _ in keys) for v in by_pair[k])
        n = c["same"] + c["opposite"]
        if n:
            vals.append(c["opposite"] / n)
    vals.sort()
    lo, hi = vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
    assert [round(lo, 4), round(hi, 4)] == pair_ci(lab, b, seed)
    return None if hi == 0 else [lo, hi]


def extra(stage):
    pairs = sorted({r["pair"] for r in S3.runlib.rows(S3.ITEMS)})
    labels = {m: {(p, q, l): o for p, q, l, o in S3.S2.labelled(rows_, S3.P4.classify).values()}
              for m, rows_ in S3.outputs(stage).items()}
    by_lang = {m: {lg: dict(opposite=sum(o == "opposite" for k, o in lab.items() if k[2] == lg),
                            one_form=sum(o in ONE for k, o in lab.items() if k[2] == lg)) for lg in ("te", "ta")}
               for m, lab in labels.items()}
    sent = dict(repeated=0, repeated_one_way=0, mixed=[], any_error=0, totals=Counter())
    for p in pairs:
        excl = incl = 0
        for lab in labels.values():
            for lg in ("te", "ta"):
                i, e = lab.get((p, "I", lg)), lab.get((p, "E", lg))
                if i in ONE and e in ONE:
                    excl += i == "opposite"
                    incl += e == "opposite"
                    sent["totals"][S3.OUTCOME[int(i == "opposite"), int(e == "opposite")]] += 1
        sent["any_error"] += excl + incl > 0
        if excl + incl > 1:
            sent["repeated"] += 1
            if min(excl, incl) == 0:
                sent["repeated_one_way"] += 1
            else:
                sent["mixed"].append(p)
    sent["totals"] = {k: sent["totals"].get(k, 0) for k in S3.OUTCOME.values()}
    boot = {m: pair_bootstrap(lab) for m, lab in labels.items()}
    return dict(stage=stage, pairs=len(pairs), by_lang=by_lang, sentences=sent, pair_bootstrap=boot)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main")
    a = ap.parse_args()
    r = extra(a.stage)
    (ROOT / "results/stage3/extra.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r["sentences"]))
