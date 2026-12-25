#!/usr/bin/env python3
"""Stage 2 analysis (PREREG.md, Stage 2, S2.4-S2.5), fixed before any Stage 2 output exists. Free.

Per OpenRouter model (labels recomputed with the frozen patterns p4 from each stored translation):
  manipulation check  share of calls with reasoning tokens per condition; mean reasoning tokens per call
  R2 (primary)        default condition, pairs P11-P50, Telugu + Tamil, both cues pooled: opposite / one-form,
                      exact Clopper-Pearson 95% interval; holds when the lower end is above 2.5%
  R2 cells            H2's original cell rule (any language x cue cell at 5% or more), as a description
  R2 new languages    the same pooled rule on Indonesian + Vietnamese (secondary), for Claude too
  R4                  lower-reasoning condition (B-off or B-low) against B-on: per pair, d = opposite outputs in
                      the lower condition minus in B-on over its eight items (2 cues x 4 languages), counting only
                      items with a one-form output in both; exact two-sided sign test on pairs with d != 0; Holm
                      across the models whose two conditions pass the manipulation check; holds when Holm rejects
                      and more pairs have d > 0; uninformative with fewer than 8 non-zero pairs
  sensitivity         the same R2 and R4 numbers under patterns p5 and the last-draft rule (scripts/08_sensitivity.py)
Every rate is reported with its one-form denominator and both / neither counts.

usage: scripts/09_stage2_score.py [--stage main] [--out results/stage2/scores.json]
"""
import argparse
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import runlib  # noqa: E402
from clusivity import patterns as P4  # noqa: E402
from clusivity import patterns_p5 as P5  # noqa: E402

spec = importlib.util.spec_from_file_location("sens", ROOT / "scripts/08_sensitivity.py")
SENS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SENS)

MODELS = {"gpt": "b-low", "gemini": "b-low", "deepseek": "b-off"}  # Mistral excluded after the canary (PREREG Stage 2, S2.2)
STUDY2 = ROOT / "results/study-stage2"
THRESH = 0.025      # R2: scoring-error rate seen in the native checks (1 of 40)
ALPHA = 0.05
MIN_NONZERO = 8     # R4: fewer non-zero pairs cannot reject at Holm's first step
PRIMARY_FROM = 11
OPP = {"E": "I", "I": "E"}


def clopper_pearson(x, n, alpha=ALPHA):
    if n == 0:
        return [None, None]

    def tail_ge(p):  # P(X >= x | p)
        return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(x, n + 1))

    def tail_le(p):  # P(X <= x | p)
        return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(0, x + 1))

    def solve(f, target, lo, hi, increasing):
        for _ in range(200):
            mid = (lo + hi) / 2
            if (f(mid) < target) == increasing:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    lower = 0.0 if x == 0 else solve(tail_ge, alpha / 2, 0.0, 1.0, True)
    upper = 1.0 if x == n else solve(tail_le, alpha / 2, 0.0, 1.0, False)
    return [lower, upper]


def sign_test(pos, neg):
    """Exact two-sided sign test p-value."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    p = 2 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, p)


def holm(pvals):
    """{name: p} -> {name: rejected} at ALPHA."""
    order = sorted(pvals, key=lambda k: pvals[k])
    rejected, m = {}, len(order)
    stop = False
    for i, k in enumerate(order):
        if not stop and pvals[k] <= ALPHA / (m - i):
            rejected[k] = True
        else:
            stop = True
            rejected[k] = False
    return rejected


def outcome(label, gold):
    return "same" if label == gold else "opposite" if label == OPP[gold] else label


def labelled(rows_, scorer):
    """id -> (pair, cue, lang, outcome) for Arm B outputs."""
    out = {}
    for r in rows_:
        base = r["id"].split("|")
        pair_cue, lang = base[0], base[1]
        _, pair, cue = pair_cue.split("-")
        out[r["id"]] = (pair, cue, lang, outcome(scorer(lang, r["answer"]["translation"]), r["answer"]["gold"]))
    return out


def pooled(lab, langs, primary=True):
    c = Counter(o for (p, cue, lg, o) in lab.values() if lg in langs and (not primary or int(p[1:]) >= PRIMARY_FROM))
    n = c["same"] + c["opposite"]
    lo, hi = clopper_pearson(c["opposite"], n)
    return dict(opposite=c["opposite"], one_form=n, both=c["both"], neither=c["neither"],
                rate=round(c["opposite"] / n, 4) if n else None, ci=[round(lo, 4) if lo is not None else None, round(hi, 4) if hi is not None else None],
                holds=bool(lo is not None and lo > THRESH))


def cells(lab):
    res = []
    for lg in ("te", "ta", "id", "vi"):
        for cue in ("I", "E"):
            c = Counter(o for (p, q, l, o) in lab.values() if l == lg and q == cue and int(p[1:]) >= PRIMARY_FROM)
            n = c["same"] + c["opposite"]
            res.append(dict(lang=lg, cue=cue, opposite=c["opposite"], one_form=n, both=c["both"], neither=c["neither"],
                            rate=round(c["opposite"] / n, 4) if n else None, at_least_5pct=bool(n and c["opposite"] / n >= 0.05)))
    return res


def r4_pairs(low, on):
    """Per pair d over items with a one-form output in both conditions."""
    lo_by = {(p, q, l): o for (p, q, l, o) in low.values()}
    on_by = {(p, q, l): o for (p, q, l, o) in on.values()}
    d = defaultdict(int)
    for k, o in lo_by.items():
        o2 = on_by.get(k)
        if o in ("same", "opposite") and o2 in ("same", "opposite"):
            d[k[0]] += (o == "opposite") - (o2 == "opposite")
    pos = sum(1 for v in d.values() if v > 0)
    neg = sum(1 for v in d.values() if v < 0)
    return dict(pairs_pos=pos, pairs_neg=neg, nonzero=pos + neg, p_exact=sign_test(pos, neg))


def manipulation(rows_, cond):
    n = len(rows_)
    with_r = sum(1 for r in rows_ if (r["usage"].get("reasoning_tokens") or 0) > 0)
    mean_r = sum((r["usage"].get("reasoning_tokens") or 0) for r in rows_) / n if n else 0
    return dict(condition=cond, calls=n, with_reasoning=with_r, share=round(with_r / n, 4) if n else None,
                mean_reasoning_tokens=round(mean_r, 1))


def load(stage, short, cond):
    s = json.loads((ROOT / f"resources/settings/stage2/{short}-{cond}.json").read_text())
    return runlib.rows(runlib.output_folder(STUDY2, stage, s) / "outputs.jsonl")


def analyse(stage, scorer):
    res, pvals = {}, {}
    for short, low_c in MODELS.items():
        rows_ = {c: load(stage, short, c) for c in ("default", low_c, "b-on")}
        lab = {c: labelled(v, scorer) for c, v in rows_.items()}
        man = {c: manipulation(rows_[c], c) for c in rows_}
        m_low, m_on = man[low_c], man["b-on"]
        if low_c == "b-off":
            low_ok = m_low["share"] is not None and m_low["share"] <= 0.5
        else:
            low_ok = m_low["calls"] > 0 and m_on["mean_reasoning_tokens"] > 0 and m_low["mean_reasoning_tokens"] <= 0.5 * m_on["mean_reasoning_tokens"]
        on_ok = m_on["share"] is not None and m_on["share"] >= 0.5
        r4 = r4_pairs(lab[low_c], lab["b-on"])
        res[short] = dict(contrast="no reasoning (b-off)" if low_c == "b-off" else "less reasoning (b-low)",
                          manipulation=man, manipulation_passes=bool(low_ok and on_ok),
                          R2_primary=pooled(lab["default"], ("te", "ta")), R2_cells=cells(lab["default"]),
                          R2_new_languages=pooled(lab["default"], ("id", "vi")),
                          R2_all_pairs_four_languages=pooled(lab["default"], ("te", "ta", "id", "vi"), primary=False),
                          rates_by_condition={c: pooled(lab[c], ("te", "ta", "id", "vi"), primary=False) for c in lab},
                          R4=r4)
        if low_ok and on_ok:
            pvals[short] = r4["p_exact"]
    rej = holm(pvals) if pvals else {}
    for short, r in res.items():
        r4 = r["R4"]
        if short not in pvals:
            r4["status"] = "not tested: manipulation check failed"
        elif r4["nonzero"] < MIN_NONZERO:
            r4["status"] = "uninformative: fewer than 8 non-zero pairs"
        else:
            r4["holm_rejected"] = rej[short]
            r4["status"] = "holds" if rej[short] and r4["pairs_pos"] > r4["pairs_neg"] else (
                "reversed" if rej[short] else "not rejected")
    holds = [k for k, r in res.items() if r["R4"]["status"] == "holds"]
    reversed_ = [k for k, r in res.items() if r["R4"]["status"] == "reversed"]
    summary = dict(
        R2_not_claude_specific=any(r["R2_primary"]["holds"] for r in res.values()),
        R4_holds_for=holds, R4_reversed_for=reversed_,
        R4_across_vendors=len(holds) >= 2 and not reversed_,
        without_reasoning_claim_for=[k for k in holds if MODELS[k] == "b-off"])
    return res, summary


def claude_new_languages(stage):
    out = {}
    for m in ("claude-sonnet-5-5", "claude-opus-5-5"):
        p = ROOT / f"resources/settings/stage2/{m}-idvi.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        rows_ = runlib.rows(runlib.output_folder(ROOT / "results/study", stage, s) / "outputs.jsonl")
        lab = labelled(rows_, P4.classify)
        out[m] = dict(R2_new_languages=pooled(lab, ("id", "vi")), R2_cells=[c for c in cells(lab) if c["lang"] in ("id", "vi")])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main")
    ap.add_argument("--out", default=str(ROOT / "results/stage2/scores.json"))
    a = ap.parse_args()
    primary, summary = analyse(a.stage, P4.classify)
    p5, s5 = analyse(a.stage, P5.classify)
    ld, sld = analyse(a.stage, lambda lg, t: P4.classify(lg, SENS.last_draft(lg, t)[0]))
    report = dict(note="PREREG.md Stage 2; analysis fixed before Stage 2 data existed. Primary: patterns p4.",
                  stage=a.stage, patterns=P4.PATTERNS_VERSION, thresholds=dict(R2_lower_bound=THRESH, alpha=ALPHA, R4_min_nonzero=MIN_NONZERO),
                  models=primary, summary=summary, claude_new_languages=claude_new_languages(a.stage),
                  sensitivity=dict(p5=dict(summary=s5, R2_primary={k: v["R2_primary"] for k, v in p5.items()}),
                                   last_draft=dict(summary=sld, R2_primary={k: v["R2_primary"] for k, v in ld.items()})))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(summary=summary, R2={k: v["R2_primary"] for k, v in primary.items()},
                          R4={k: v["R4"] for k, v in primary.items()}), indent=1))


if __name__ == "__main__":
    main()
