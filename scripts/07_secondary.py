#!/usr/bin/env python3
"""Secondary analyses for the main stage (PREREG section 3: H3, H4; "reported whatever the tests show"). Free.

PREREG names H3 (direction E rate above direction I, per system, paired by language) and H4 (the rate falls
from sentence-only to full-talk context) but fixes no test for either. This script uses the scorer's own
talk-clustered percentile bootstrap (scripts/03_score.py: boot, seed and resample count), chosen on Dec 11
after the main results were seen; the paper says so.

  H3  per model x language at full-talk context: rate(E) - rate(I), interval by talk; pooled over languages.
  H4  per model x language x direction: rate(sentence) - rate(full talk) on the same items, interval by talk;
      pooled over languages per direction; also prev5 - full talk.
  Commitment rate (outputs with exactly one form / all outputs) per model x context and for partner translators.

usage: scripts/07_secondary.py [--out results/main/secondary.json]
"""
import argparse
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from runlib import output_folder, rows  # noqa: E402
from clusivity.patterns import classify  # noqa: E402

spec = importlib.util.spec_from_file_location("score", ROOT / "scripts/03_score.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
MODELS = ["claude-sonnet-5-5", "claude-opus-5-5"]
LANGS = ["id", "vi", "mr", "ta", "te", "ml"]
CTX = ["sentence", "prev5", "talk"]


def rate_of(labels_gold):
    return S.rate(S.counts(labels_gold))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/main/secondary.json"))
    a = ap.parse_args()
    items = {r["id"]: r for r in rows(ROOT / "items/draft/armA-pilot.jsonl")}
    lab = {}  # (model, base item id, ctx) -> label
    hashes, ids = set(), {}
    for m in MODELS:
        st = json.loads((ROOT / f"resources/settings/{m}.json").read_text())
        for r in rows(output_folder(ROOT / "results/study", "main", st) / "outputs.jsonl"):
            p = r["id"].split("|")
            if p[0].startswith("A-") and p[0] in items:
                lab[(m, p[0], p[1])] = classify(items[p[0]]["lang"], r["answer"]["translation"])
                hashes.add(r["settings_hash"])
                ids[r["id"]] = (m, p[0], p[1])
    out = {"note": "Test choice for H3/H4 made on 2026-12-11 after the main results were seen (PREREG fixes none).",
           "bootstrap": {"resamples": S.B, "seed": S.SEED, "unit": "talk"}, "H3": [], "H4": [], "commitment": []}

    def units_of(rs):
        u = defaultdict(list)
        for x in rs:
            u[x["unit"]].append(x)
        return u

    for m in MODELS:
        # H3: rate(E) - rate(I) at full talk
        for lang in LANGS + ["all"]:
            rs = [dict(unit=(it["lang"], it["talk"]), gold=it["gold"], label=lab[(m, i, "talk")])
                  for i, it in items.items() if (lang == "all" or it["lang"] == lang) and (m, i, "talk") in lab]

            def diff(s):
                e = rate_of((x["label"], x["gold"]) for x in s if x["gold"] == "E")
                i_ = rate_of((x["label"], x["gold"]) for x in s if x["gold"] == "I")
                return None if e is None or i_ is None else e - i_
            out["H3"].append(dict(model=m, lang=lang, diff=S.r4(diff(rs)), ci=S.boot(units_of(rs), diff)))
        # H4: sentence - talk and prev5 - talk, same items
        for lang in LANGS + ["all"]:
            for g in ("E", "I"):
                rs = [dict(unit=(it["lang"], it["talk"]), gold=g, **{c: lab.get((m, i, c)) for c in CTX})
                      for i, it in items.items() if (lang == "all" or it["lang"] == lang) and it["gold"] == g
                      and all((m, i, c) in lab for c in CTX)]
                for frm in ("sentence", "prev5"):
                    def d(s, frm=frm):
                        x = rate_of((y[frm], y["gold"]) for y in s)
                        t = rate_of((y["talk"], y["gold"]) for y in s)
                        return None if x is None or t is None else x - t
                    out["H4"].append(dict(model=m, lang=lang, gold=g, contrast=f"{frm} - talk", items=len(rs),
                                          diff=S.r4(d(rs)), ci=S.boot(units_of(rs), d)))
        # commitment rate per context, all languages
        for c in CTX:
            cnt = Counter(lab[(m, i, c)] for i in items if (m, i, c) in lab)
            n = sum(cnt.values())
            out["commitment"].append(dict(who=m, ctx=c, one_form=cnt["E"] + cnt["I"], n=n,
                                          both=cnt["both"], neither=cnt["neither"],
                                          rate=S.r4((cnt["E"] + cnt["I"]) / n)))
    cnt = Counter(p for it in items.values() for p in it["partners"].values())
    n = sum(cnt.values())
    out["commitment"].append(dict(who="partners", ctx="n/a", one_form=cnt["E"] + cnt["I"], n=n,
                                  both=cnt["both"], neither=cnt["neither"], rate=S.r4((cnt["E"] + cnt["I"]) / n)))
    # Arm A by thinking (observational: adaptive thinking decides when to think)
    think = {}
    for u in rows(ROOT / "results/study/usage.jsonl"):
        if u.get("settings_hash") in hashes and u.get("id") in ids and "batch_id" in u:
            think[ids[u["id"]]] = ((u["usage"].get("output_tokens_details") or {}).get("thinking_tokens") or 0) > 0
    out["armA_thinking"] = []
    for m in MODELS:
        for c in CTX + ["all"]:
            for g in ("E", "I"):
                for t in (True, False):
                    lg = [(lab[k], items[k[1]]["gold"]) for k in lab if k[0] == m and (c == "all" or k[2] == c)
                          and items[k[1]]["gold"] == g and think.get(k) is t]
                    cn = S.counts(lg)
                    out["armA_thinking"].append(dict(model=m, ctx=c, gold=g, thinking=t, n=len(lg), **cn, rate=S.r4(S.rate(cn))))
        # share of calls with thinking, by context
        for c in CTX:
            ks = [k for k in lab if k[0] == m and k[2] == c and k in think]
            out["armA_thinking"].append(dict(model=m, ctx=c, share_thinking=S.r4(sum(think[k] for k in ks) / len(ks)), calls=len(ks)))
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for k in ("armA_thinking",):
        print(k)
        for r in out[k]:
            if k != "H4" or r["lang"] == "all":
                print("  ", r)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
