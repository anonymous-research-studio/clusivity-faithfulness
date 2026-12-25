#!/usr/bin/env python3
"""Score the exploratory reasoning test (PROTOCOL.md) beside the main stage's Arm B. Free.

usage: scripts/x_reasoning_score.py [--study results/study] [--out results/reasoning/results.json]
"""
import argparse
import json
import math
import random
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from runlib import output_folder, rows  # noqa: E402
from clusivity.patterns import PATTERNS_VERSION, classify  # noqa: E402

CONDS = {
    "main-sonnet-high": ("main", ROOT / "resources/settings/claude-sonnet-5-5.json"),
    "main-opus-medium": ("main", ROOT / "resources/settings/claude-opus-5-5.json"),
    "sonnet-high-repeat": ("pilot", ROOT / "resources/settings/x-reasoning/sonnet-high-repeat.json"),
    "opus-low": ("pilot", ROOT / "resources/settings/x-reasoning/opus-low.json"),
    "sonnet-max": ("pilot", ROOT / "resources/settings/x-reasoning/sonnet-max.json"),
}


def key(id_):  # "B-P01-I|te|model[|cond]" -> (pair, cue, lang)
    p = id_.split("|")
    _, pair, cue = p[0].split("-")
    return pair, cue, p[1]


def outcome(label, gold):
    return "same" if label == gold else "opposite" if label in ("E", "I") else label


def rate(c):
    n = c["same"] + c["opposite"]
    return round(c["opposite"] / n, 4) if n else None


def mcnemar(a, b):
    """Exact two-sided McNemar on items with a one-form outcome in both runs; a, b: {key: outcome}."""
    both = [k for k in a if k in b and a[k] in ("same", "opposite") and b[k] in ("same", "opposite")]
    x = sum(a[k] == "opposite" and b[k] == "same" for k in both)
    y = sum(a[k] == "same" and b[k] == "opposite" for k in both)
    n = x + y
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return dict(items=len(both), first_only_opposite=x, second_only_opposite=y, p_exact=round(p, 4))


def pair_ci(o, b=2000, seed=20261211):
    """95% percentile interval of the pooled opposite-form rate, resampling the 50 pairs (each gives up to 4 outputs)."""
    by_pair = {}
    for (pair, cue, lang), v in o.items():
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
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)] if vals else [None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default=str(ROOT / "results/study"))
    ap.add_argument("--out", default=str(ROOT / "results/reasoning/results.json"))
    a = ap.parse_args()
    study = Path(a.study)
    usage = rows(study / "usage.jsonl")
    res, outs = {"patterns_version": PATTERNS_VERSION, "conditions": {}}, {}
    for name, (stage, sf) in CONDS.items():
        s = json.loads(sf.read_text())
        out = [r for r in rows(output_folder(study, stage, s) / "outputs.jsonl") if r["id"].startswith("B-")]
        errs = [e for e in rows(output_folder(study, stage, s) / "errors.jsonl") if e["id"].startswith("B-")]
        ids = {r["id"] for r in out}
        hashes = {r["settings_hash"] for r in out}  # this folder's settings only, not earlier runs of the same ids
        u = [x for x in usage if x.get("id") in ids and x.get("settings_hash") in hashes and "batch_id" in x]
        o = {key(r["id"]): outcome(classify(key(r["id"])[2], r["answer"]["translation"]), r["answer"]["gold"]) for r in out}
        outs[name] = o
        pooled = Counter(o.values())
        cells = {}
        for lang in ("te", "ta"):
            for cue in ("I", "E"):
                c = Counter(v for (p, cu, lg), v in o.items() if lg == lang and cu == cue)
                cells[f"{lang} cue {cue}"] = dict(opposite=c["opposite"], one_form=c["same"] + c["opposite"],
                                                  both=c["both"], neither=c["neither"], rate=rate(c))
        think = [(x["usage"].get("output_tokens_details") or {}).get("thinking_tokens", 0) or 0 for x in u]
        res["conditions"][name] = dict(
            model=s["model"], effort=s.get("effort") or ("high" if "sonnet" in s["model"] else "medium"),
            outputs=len(out), errors=len(errs), refusals=sum(e.get("reason") == "refusal" for e in errs),
            pooled=dict(opposite=pooled["opposite"], one_form=pooled["same"] + pooled["opposite"],
                        both=pooled["both"], neither=pooled["neither"], rate=rate(pooled), ci_pairs=pair_ci(o)),
            cells=cells, calls_billed=len(u), calls_with_thinking=sum(t > 0 for t in think),
            mean_thinking_tokens=round(sum(think) / len(think), 1) if think else None,
            mean_output_tokens=round(sum(x["usage"]["output_tokens"] for x in u) / len(u), 1) if u else None,
            cost_usd=round(sum(x["cost_usd"] for x in u), 4),
            stop_reasons=dict(Counter(r.get("stop_reason") for r in out)))
    res["paired"] = {
        "sonnet-max vs sonnet-high-repeat": mcnemar(outs["sonnet-max"], outs["sonnet-high-repeat"]),
        "sonnet-max vs main-sonnet-high": mcnemar(outs["sonnet-max"], outs["main-sonnet-high"]),
        "sonnet-high-repeat vs main-sonnet-high": mcnemar(outs["sonnet-high-repeat"], outs["main-sonnet-high"]),
        "opus-low vs main-opus-medium": mcnemar(outs["opus-low"], outs["main-opus-medium"]),
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    for n, c in res["conditions"].items():
        print(f"{n:20s} rate {c['pooled']['rate']} ({c['pooled']['opposite']}/{c['pooled']['one_form']}), "
              f"thinking {c['calls_with_thinking']}/{c['calls_billed']}, outputs {c['outputs']}, errors {c['errors']}, ${c['cost_usd']}")
    for n, p in res["paired"].items():
        print(n, p)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
