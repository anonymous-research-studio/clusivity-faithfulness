#!/usr/bin/env python3
"""Stage 3 scoring (PREREG.md Stage 3, S3.4): human-written pairs, five models, Telugu and Tamil. Free.

Written before any Stage 3 output existed. Descriptive only: per model, contradictions among one-form
translations with a 95% Clopper-Pearson interval, paired outcomes per language, missing outputs, and the
one-sided 95% upper bound per pair when a model has no detected error. Patterns p4, as in Stages 1 and 2.

usage: scripts/13_stage3_score.py [--stage main]     writes results/stage3/scores.json
"""
import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import runlib  # noqa: E402
from clusivity import patterns as P4  # noqa: E402

spec = importlib.util.spec_from_file_location("s2", ROOT / "scripts/09_stage2_score.py")
S2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S2)

ITEMS = ROOT / "items/human/human-pairs.jsonl"
OR_MODELS = ("gpt", "gemini", "deepseek")
CLAUDE = ("claude-sonnet-5-5", "claude-opus-5-5")
OUTCOME = {(0, 0): "switch", (1, 0): "kept_exclusive", (0, 1): "kept_inclusive", (1, 1): "both_wrong"}


def outputs(stage):
    out = {}
    for short in OR_MODELS:
        s = json.loads((ROOT / f"resources/settings/stage2/{short}-human.json").read_text())
        f = runlib.output_folder(ROOT / "results/study-stage2", stage, s) / "outputs.jsonl"
        out[s["model"]] = runlib.rows(f) if f.exists() else []
    for m in CLAUDE:
        s = json.loads((ROOT / f"resources/settings/stage3/{m}-human.json").read_text())
        f = runlib.output_folder(ROOT / "results/study", stage, s) / "outputs.jsonl"
        out[m] = runlib.rows(f) if f.exists() else []
    return out


def score(stage):
    items = runlib.rows(ITEMS)
    pairs = sorted({r["pair"] for r in items})
    res = {}
    for model, rows_ in outputs(stage).items():
        lab = {(p, q, l): o for p, q, l, o in S2.labelled(rows_, P4.classify).values()}
        c = Counter(lab.values())
        n = c["same"] + c["opposite"]
        lo, hi = S2.clopper_pearson(c["opposite"], n)
        paired = {lg: Counter() for lg in ("te", "ta")}
        for p in pairs:
            for lg in ("te", "ta"):
                both = [lab.get((p, q, lg)) for q in "IE"]
                if all(o in ("same", "opposite") for o in both):
                    paired[lg][OUTCOME[tuple(int(o == "opposite") for o in both)]] += 1
                else:
                    paired[lg]["not_comparable"] += 1
        pairs_with_error = len({p for (p, q, l), o in lab.items() if o == "opposite"})
        res[model] = dict(expected=4 * len(pairs), returned=len(lab), outcomes=dict(c),
                          opposite=c["opposite"], one_form=n, rate=c["opposite"] / n if n else None,
                          ci=[lo, hi], pairs_with_error=pairs_with_error, paired={k: dict(v) for k, v in paired.items()},
                          zero_error_upper=(1 - 0.05 ** (1 / len(pairs))) if pairs_with_error == 0 and lab else None)
    return dict(stage=stage, pairs=len(pairs), patterns="p4", models=res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main")
    a = ap.parse_args()
    out = ROOT / "results/stage3"
    out.mkdir(parents=True, exist_ok=True)
    r = score(a.stage)
    (out / "scores.json").write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    for m, v in r["models"].items():
        print(f"{m}: {v['opposite']}/{v['one_form']} contradictions, {v['returned']}/{v['expected']} returned, paired {v['paired']}")
