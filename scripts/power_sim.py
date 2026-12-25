"""Power simulation for H1 (PREREG section 3), Dec 10, 2026. Free; needs numpy. Run from the repository root.

Uses the current Arm A items (items/draft/armA-pilot.jsonl), their talks and the partner translators' real
outcomes. Simulates systems whose opposite-form rate is the partner rate plus a true gap, with 5% of outputs
using both or neither and errors independent of the partners' and of each other.

Two rules are simulated in the same runs:
  single system: one simulated system is tested;
  better of two: two simulated systems with the same true gap; the better one is selected with
                 decision.select_model (the frozen rule) on its full-talk rates, then tested.
The test is decision.classify_language: observed gap >= 10 points and paired 95% interval lower endpoint
above 0 in some direction. Each run covers all six languages together, so "N of 6" is counted directly.

usage: python scripts/power_sim.py [--runs 300] [--boot 1000] > results/power-sim.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clusivity import decision  # noqa: E402

OPP = {"E": "I", "I": "E"}
LANGS = ("id", "vi", "mr", "ta", "te", "ml")


def setup(items, lang, g, rng, boot):
    d = [x for x in items if x["lang"] == lang and x["gold"] == g]
    talks = sorted({x["talk"] for x in d})
    ti = {t: i for i, t in enumerate(talks)}
    T = len(talks)
    tix = np.array([ti[x["talk"]] for x in d])
    ho, hc = np.zeros(T), np.zeros(T)
    for x in d:
        for p in x["partners"].values():
            if p in (g, OPP[g]):
                hc[ti[x["talk"]]] += 1
                ho[ti[x["talk"]]] += p == OPP[g]
    W = rng.multinomial(T, [1 / T] * T, size=boot)
    return dict(n=len(d), T=T, tix=tix, hr=ho.sum() / hc.sum(), W=W, Hb=(W @ ho) / (W @ hc))


def draw(c, gap, rng):
    com = rng.random(c["n"]) < 0.95
    opp = (rng.random(c["n"]) < min(c["hr"] + gap, 0.95)) & com
    return np.bincount(c["tix"], opp, c["T"]), np.bincount(c["tix"], com, c["T"])


def cellstats(c, so, sc):
    rate = so.sum() / sc.sum()
    lo = float(np.quantile((c["W"] @ so) / (c["W"] @ sc) - c["Hb"], 0.025))
    return dict(rate=rate, gap=rate - c["hr"], gap_lo=lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    items = [json.loads(l) for l in open(ROOT / "items" / "draft" / "armA-pilot.jsonl")]
    C = {(l, g): setup(items, l, g, rng, a.boot) for l in LANGS for g in ("E", "I")}
    out = ["# H1 power simulation (Dec 10, 2026)", "",
           f"`scripts/power_sim.py --runs {a.runs} --boot {a.boot}`, numpy seed 1, items `armA-pilot.jsonl` "
           "(patterns p4). Errors independent of the partners' and between the two models; 5% both/neither.", ""]
    for gap in (0.0, 0.10, 0.15):
        res = {k: {l: 0 for l in LANGS} for k in ("single", "best")}
        dirfp = {k: {(l, g): 0 for l in LANGS for g in ("E", "I")} for k in ("single", "best")}
        nof6 = {k: [] for k in ("single", "best")}
        for _ in range(a.runs):
            npass = {"single": 0, "best": 0}
            for l in LANGS:
                cand = {}
                for mname in ("model-a", "model-b"):
                    cand[mname] = {g: cellstats(C[(l, g)], *draw(C[(l, g)], gap, rng)) for g in ("E", "I")}
                for k, cells in (("single", cand["model-a"]), ("best", cand[decision.select_model(cand)])):
                    passed = decision.classify_language(cells) == "gap"
                    res[k][l] += passed
                    npass[k] += passed
                    for g in ("E", "I"):
                        dirfp[k][(l, g)] += cells[g]["gap"] >= decision.GAP_MIN and cells[g]["gap_lo"] > 0
            for k in npass:
                nof6[k].append(npass[k])
        out += [f"## True gap {gap * 100:+.0f} points in every language and direction", "",
                "| Rule | " + " | ".join(LANGS) + " | >=3 of 6 | >=4 of 6 | >=5 of 6 |",
                "|---|" + "---|" * (len(LANGS) + 3)]
        for k, name in (("single", "single system"), ("best", "better of two (frozen selection)")):
            n = np.array(nof6[k])
            out.append(f"| {name} | " + " | ".join(f"{res[k][l] / a.runs:.2f}" for l in LANGS)
                       + f" | {(n >= 3).mean():.2f} | {(n >= 4).mean():.2f} | {(n >= 5).mean():.2f} |")
        if gap == 0.0:
            out += ["", "Share of runs in which one direction passes with no true gap (per direction, "
                        f"{a.runs} runs):", ""]
            for k, name in (("single", "single system"), ("best", "better of two")):
                v = [x / a.runs for x in dirfp[k].values()]
                out.append(f"- {name}: {min(v) * 100:.1f}% to {max(v) * 100:.1f}%")
        out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
