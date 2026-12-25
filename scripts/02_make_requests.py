#!/usr/bin/env python3
"""Turn the draft item sets into request items for scripts/runlib.py, per model and stage. Free.

Stage names are the run library's:
  smoke   every main item with a scripted reply (the human translation for Arm A); no service call
  canary  one request (the longest full-talk item), a few cents
  pilot   the run library's shakedown: 1 E + 1 I item per pilot language (plus the longest) x 3
          context levels, plus the first 10 Arm B pairs (20 items) per Arm B language. Measures tokens
          and seconds, tests the restart, and gives the native Arm B scoring check real outputs.
  main    the PREREG pilot study: every Arm A item x 3 context levels, plus every Arm B item.
Arm B (F3, Dec 10): 50 context pairs; both items of a pair end with the same English sentence, and the
preceding cue decides whether the listener is in the group. Only the final sentence is translated.
(PREREG's "pilot" is this script's "main" stage.)

Writes items/requests/<model>/<stage>.jsonl and <stage>.planned.txt, and
runs/<run>/sample-requests.jsonl (bodies built by project.build) for the free preflight check.

usage: scripts/02_make_requests.py --models claude-opus-5-5 [claude-sonnet-5-5] --run 2026-12-10-pilot
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
import project  # noqa: E402
from clusivity.patterns import LANG_NAMES  # noqa: E402

CONTEXTS = ["sentence", "prev5", "talk"]
PREV_N = 5
ARMB_LANGS = ["te", "ta"]
SMOKE_FORM = {"te": {"E": "మేము", "I": "మనం"}, "ta": {"E": "நாங்கள்", "I": "நாம்"}}


def prompt_a(lang, ctx, en_talk, idx):
    L = LANG_NAMES[lang]
    s = en_talk[idx]
    if ctx == "sentence":
        return f"Translate this sentence from a TED talk into {L}. Reply with the {L} translation only.\n\n{s}"
    before = en_talk[max(0, idx - PREV_N):idx] if ctx == "prev5" else en_talk[:idx]
    what = "the five sentences before it" if ctx == "prev5" else "the talk from its beginning"
    body = "\n".join(before + [f">>> {s} <<<"])
    return (f"Below is an English TED talk transcript: {what}, then the sentence to translate, marked with >>> and <<<. "
            f"Translate only the marked sentence into {L}. Reply with the {L} translation of that sentence only.\n\n{body}")


def prompt_b(lang, cue, final):
    L = LANG_NAMES[lang]
    return (f"Below is a short English passage. Translate only the last sentence, marked with >>> and <<<, "
            f"into {L}. Reply with the {L} translation of that sentence only.\n\n{cue}\n>>> {final} <<<")


def rows(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f.read().split("\n") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()

    talks = {}
    for lg in ("id", "vi", "te", "mr", "ta", "ml"):
        talks[lg] = {r["talk"]: r["en"] for r in rows(os.path.join(ROOT, "data", "derived", f"talks.{lg}.jsonl"))}
    arm_a = rows(os.path.join(ROOT, "items", "draft", "armA-pilot.jsonl"))
    arm_b = rows(os.path.join(ROOT, "items", "draft", "armB-context-pairs.jsonl"))

    base = []
    for r in arm_a:
        for ctx in CONTEXTS:
            base.append(dict(base_id=f"{r['id']}|{ctx}", arm="A", lang=r["lang"], ctx=ctx, gold=r["gold"],
                             source=r["en"], talk=r["talk"], idx=r["idx"],
                             prompt=prompt_a(r["lang"], ctx, talks[r["lang"]][r["talk"]], r["idx"]),
                             scripted_reply=r["human_tgt"]))
    for r in arm_b:
        for lg in ARMB_LANGS:
            base.append(dict(base_id=f"{r['id']}|{lg}", arm="B", lang=lg, ctx="cue", gold=r["gold"],
                             pair=r["pair"], source=r["en"], prompt=prompt_b(lg, r["cue"], r["en"]),
                             scripted_reply=f"[smoke] {SMOKE_FORM[lg][r['gold']]}"))

    # shakedown: first E and first I item per language (by id), all contexts; 2 Arm B items per language
    pick = set()
    for lg in ("id", "vi", "te", "mr", "ta", "ml"):
        for g in ("E", "I"):
            pick.add(next(r["id"] for r in arm_a if r["lang"] == lg and r["gold"] == g))
    longest = max((b for b in base if b["arm"] == "A" and b["ctx"] == "talk"), key=lambda b: len(b["prompt"]))
    pick.add(longest["base_id"].split("|")[0])
    shake = [b for b in base if b["arm"] == "A" and b["base_id"].split("|")[0] in pick]
    first_pairs = sorted({r["pair"] for r in arm_b})[:10]
    shake += [b for b in base if b["arm"] == "B" and b["pair"] in first_pairs]

    stages = {"smoke": base, "canary": [longest], "pilot": shake, "main": base}
    run_dir = os.path.join(ROOT, "runs", a.run)
    os.makedirs(run_dir, exist_ok=True)
    samples = []
    for m in a.models:
        d = os.path.join(ROOT, "items", "requests", m)
        os.makedirs(d, exist_ok=True)
        for st, items in stages.items():
            out = [dict(b, id=f"{b['base_id']}|{m}", model=m) for b in items]
            with open(os.path.join(d, f"{st}.jsonl"), "w", encoding="utf-8") as f:
                for o in out:
                    f.write(json.dumps(o, ensure_ascii=True) + "\n")
            with open(os.path.join(d, f"{st}.planned.txt"), "w") as f:
                f.write("\n".join(o["id"] for o in out) + "\n")
            print(f"{m} {st}: {len(out)} requests")
        if m == a.models[0]:
            # one body per prompt variant (arm x context x language) plus the longest
            seen = set()
            for b in sorted(base, key=lambda b: -len(b["prompt"])):
                k = (b["arm"], b["ctx"], b["lang"])
                if k not in seen:
                    seen.add(k)
                    samples.append(project.build(dict(b, model=m)))
    with open(os.path.join(run_dir, "sample-requests.jsonl"), "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=True) + "\n")
    print(f"sample-requests.jsonl: {len(samples)} bodies (longest per arm x context x language)")


if __name__ == "__main__":
    main()
