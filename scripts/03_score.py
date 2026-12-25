#!/usr/bin/env python3
"""Score run outputs. Free; DRAFT until frozen. Rules: PREREG sections 2.3, 3 and 5 (Dec 10 revision).

Every translation, system output or partner translator's, gets one of four outcomes against the
target translator's form (the gold): same, opposite, both, neither. Systems and partner translators
are scored on the same items under the same eligibility rule (items/draft/build-report.md).

Headline (F1): opposite-form rate per direction, by language and context level:
  opposite / (same + opposite), with the both and neither counts shown beside it.
  Direction E = the target translator excluded the listener (opposite = listener wrongly included);
  direction I = the translator included the listener (opposite = listener wrongly excluded).
  Human comparison: the same rate over partner translations of the same items.
  Gap = system rate - partner rate, with a paired 95% bootstrap interval resampled by talk.
Secondary: agreement (same / all outputs), consensus-subset agreement.
Arm B (context pairs): opposite-form rate per cue direction, and per pair whether the form follows the cue.

Labels are recomputed from each stored translation with the current patterns (so a pattern fix after a
run needs no new calls); rows whose run-time label differs are counted. Missing planned ids are listed.

usage: scripts/03_score.py --stage main --models claude-sonnet-5-5 claude-opus-5-5 --out results/pilot
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from runlib import output_folder, rows  # noqa: E402
from clusivity.patterns import PATTERNS_VERSION, classify  # noqa: E402
from clusivity import decision  # noqa: E402

B = 2000
# Thresholds, model selection and the go / no-go table live in src/clusivity/decision.py (PREREG sections 3 and 5).
PRIMARY_FROM = 11  # H2 primary set: pairs P11-P50 (P01-P10 were seen in the shakedowns before H2 was settled)
SEED = 20261210
OPP = {"E": "I", "I": "E"}
OUTCOMES = ("same", "opposite", "both", "neither")


def outcome(label, gold):
    return "same" if label == gold else "opposite" if label == OPP[gold] else label


def rate(c):
    com = c["same"] + c["opposite"]
    return c["opposite"] / com if com else None


def counts(labels_gold):
    c = Counter(outcome(l, g) for l, g in labels_gold)
    return {k: c[k] for k in OUTCOMES}


def boot(units, stat):
    """Percentile 95% interval of stat over talk-clustered resamples. units: {talk: [rows]}."""
    rng = random.Random(SEED)
    keys = sorted(units)
    vals = []
    for _ in range(B):
        v = stat([r for k in (rng.choice(keys) for _ in keys) for r in units[k]])
        if v is not None:
            vals.append(v)
    if not vals:
        return [None, None]
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)]


def r4(x):
    return None if x is None else round(x, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--study", default=os.path.join(ROOT, "results", "study"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    items = {r["id"]: r for r in rows(Path(ROOT, "items", "draft", "armA-pilot.jsonl"))}
    report = {"stage": a.stage, "patterns_version": PATTERNS_VERSION,
              "bootstrap": {"resamples": B, "seed": SEED, "unit": "talk"},
              "armA": [], "armA_secondary": [], "armB": [], "armB_pairs": [], "inputs": {}}
    for m in a.models:
        settings = json.load(open(os.path.join(ROOT, "resources", "settings", f"{m}.json")))
        f = output_folder(a.study, a.stage, settings) / "outputs.jsonl"
        out = rows(f)
        planned_f = Path(ROOT, "items", "requests", m, f"{a.stage}.planned.txt")
        planned = planned_f.read_text().split() if planned_f.exists() else []
        stored = {r["id"] for r in out}
        missing = [i for i in planned if i not in stored]
        relabelled = 0
        for r in out:
            parts = r["id"].split("|")
            lang = parts[0].split("-")[1] if parts[0].startswith("A-") else parts[1]
            new = classify(lang, r["answer"]["translation"])
            relabelled += new != r["answer"]["label"]
            r["answer"]["label"] = new
        report["inputs"][m] = {"file": os.path.relpath(f, ROOT), "rows": len(out),
                               "planned": len(planned), "missing": len(missing), "missing_ids": missing[:50],
                               "labels_changed_by_current_patterns": relabelled,
                               "sha256": hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None,
                               "served_models": sorted({str(r.get("served_model")) for r in out})}
        cells = defaultdict(list)
        bcells = defaultdict(dict)
        not_in_items = []
        for r in out:
            parts = r["id"].split("|")
            if parts[0].startswith("A-"):
                if parts[0] not in items:  # item no longer in the current set (e.g. redrawn after a pattern fix)
                    not_in_items.append(r["id"])
                    continue
                it = items[parts[0]]
                cells[(it["lang"], parts[1])].append(dict(
                    talk=it["talk"], gold=it["gold"], label=r["answer"]["label"],
                    partners=list(it["partners"].values()), consensus=it["consensus"]))
            else:
                pair, g = parts[0].split("-")[1], parts[0].split("-")[2]
                bcells[parts[1]].setdefault(pair, {})[g] = r["answer"]["label"]
        report["inputs"][m]["outputs_not_in_current_items"] = len(not_in_items)
        if not_in_items:
            print(f"WARNING {m}: {len(not_in_items)} outputs are for items not in the current item set; skipped")

        for (lang, ctx), rs in sorted(cells.items()):
            for g in ("E", "I"):
                d = [x for x in rs if x["gold"] == g]
                units = defaultdict(list)
                for x in d:
                    units[x["talk"]].append(x)
                sys_c = lambda s: counts((x["label"], x["gold"]) for x in s)
                hum_c = lambda s: counts((p, x["gold"]) for x in s for p in x["partners"])
                sr = lambda s: rate(sys_c(s))
                hr = lambda s: rate(hum_c(s))
                gap = lambda s: (sr(s) - hr(s)) if s and sr(s) is not None and hr(s) is not None else None
                report["armA"].append(dict(
                    model=m, lang=lang, ctx=ctx, gold=g, items=len(d), talks=len(units),
                    system=dict(**sys_c(d), opposite_rate=r4(sr(d)), ci=boot(units, sr)),
                    partners=dict(**hum_c(d), translations=sum(len(x["partners"]) for x in d),
                                  opposite_rate=r4(hr(d)), ci=boot(units, hr)),
                    gap=r4(gap(d)), gap_ci=boot(units, gap)))
            cons = [x for x in rs if x["consensus"]]
            report["armA_secondary"].append(dict(
                model=m, lang=lang, ctx=ctx, n=len(rs),
                agreement=r4(sum(x["label"] == x["gold"] for x in rs) / len(rs)),
                consensus_n=len(cons),
                consensus_agreement=r4(sum(x["label"] == x["gold"] for x in cons) / len(cons)) if cons else None))

        sets = {"primary P11-P50": lambda n: n >= PRIMARY_FROM, "all P01-P50": lambda n: True}
        for lang, pairs in sorted(bcells.items()):
            for set_name, keep in sets.items():
                sel = {p: v for p, v in pairs.items() if keep(int(p[1:]))}
                for g in ("E", "I"):
                    c = counts((p[g], g) for p in sel.values() if g in p)
                    report["armB"].append(dict(model=m, lang=lang, set=set_name, cue=g, **c,
                                               one_form=c["same"] + c["opposite"], opposite_rate=r4(rate(c))))
                kinds = Counter()
                for p in sel.values():
                    if "E" not in p or "I" not in p:
                        kinds["incomplete"] += 1
                    elif p["I"] == "I" and p["E"] == "E":
                        kinds["follows cue"] += 1
                    elif p["I"] == p["E"] and p["I"] in ("E", "I"):
                        kinds[f"same form for both cues ({p['I']})"] += 1
                    elif p["I"] == "E" and p["E"] == "I":
                        kinds["reversed"] += 1
                    else:
                        kinds["both or neither in at least one"] += 1
                report["armB_pairs"].append(dict(model=m, lang=lang, set=set_name, pairs=len(sel), **kinds))

    # Go / no-go: PREREG section 5 (settled Dec 10), rules in src/clusivity/decision.py.
    full = [c for c in report["armA"] if c["ctx"] == "talk"]
    by_lang = defaultdict(dict)
    for c in full:
        by_lang[c["lang"]].setdefault(c["model"], {})[c["gold"]] = dict(
            rate=c["system"]["opposite_rate"], gap=c["gap"], gap_lo=c["gap_ci"][0], cell=c)
    langs = {}
    for lang in sorted(set(decision.LANGS) | set(by_lang)):
        cands = by_lang.get(lang, {})
        m = decision.select_model(cands)
        cls = decision.classify_language(cands[m] if m else None)
        langs[lang] = dict(selected_model=m, class_=cls, **{g: dict(system=cands[m][g]["rate"],
                           partners=cands[m][g]["cell"]["partners"]["opposite_rate"],
                           gap=cands[m][g]["gap"], gap_ci=cands[m][g]["cell"]["gap_ci"]) for g in ("E", "I") if m})
    a_row, a_rows = decision.arm_a_row({l: d["class_"] for l, d in langs.items()})

    def h2_cells(set_name, cues=("E", "I")):
        cells = [dict(model=c["model"], lang=c["lang"], cue=c["cue"], opposite=c["opposite"], one_form=c["one_form"],
                      both=c["both"], neither=c["neither"], rate=c["opposite_rate"])
                 for c in report["armB"] if c["set"] == set_name and c["cue"] in cues]
        seen = {(c["model"], c["lang"], c["cue"]) for c in cells}
        for mm, lg, g in ((mm, lg, g) for mm in a.models for lg in ("te", "ta") for g in cues):
            if (mm, lg, g) not in seen:  # no outputs at all: a zero one-form denominator
                cells.append(dict(model=mm, lang=lg, cue=g, opposite=0, one_form=0, both=0, neither=0, rate=None))
        return sorted(cells, key=lambda c: (c["model"], c["lang"], c["cue"]))

    h2 = {}
    for name, set_name, cues in (("primary: both cue directions, pairs P11-P50", "primary P11-P50", ("E", "I")),
                                 ("all pairs: both cue directions, P01-P50", "all P01-P50", ("E", "I")),
                                 ("original rule: exclusive after an inclusive cue, P01-P50", "all P01-P50", ("I",))):
        cells = h2_cells(set_name, cues)
        st, poss = decision.h2_status(cells)
        h2[name] = dict(status=st, cells=cells)
        if name.startswith("primary"):
            h2_poss = poss
    v, vs = decision.verdict(a_rows, h2_poss)
    report["gonogo"] = dict(
        verdict=v, possible_verdicts=vs,
        arm_a=dict(row=a_row, possible_rows=a_rows, min_langs=decision.MIN_LANGS,
                   counts={k: sum(d["class_"] == k for d in langs.values()) for k in ("gap", "below5", "mixed", "unevaluable")},
                   languages=langs),
        h2=h2,
        notes=["PREREG section 5 (settled Dec 10). The verdict uses the H2 primary set; the other two H2 sets are reported beside it.",
               "Rates exclude both/neither; every H2 cell shows its opposite count and one-form denominator."])
    os.makedirs(a.out, exist_ok=True)
    json.dump(report, open(os.path.join(a.out, "scores.json"), "w"), indent=1)
    json.dump(report["gonogo"], open(os.path.join(a.out, "gonogo.json"), "w"), indent=1)
    lines = ["| Model | Lang | Context | Gold | System rate | Same | Opp | Both | Neither | Partner rate | Same | Opp | Both | Neither | Gap [95% CI] |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in report["armA"]:
        s, p = c["system"], c["partners"]
        lines.append(f"| {c['model']} | {c['lang']} | {c['ctx']} | {c['gold']} | {s['opposite_rate']} | {s['same']} | {s['opposite']} | "
                     f"{s['both']} | {s['neither']} | {p['opposite_rate']} | {p['same']} | {p['opposite']} | {p['both']} | {p['neither']} | "
                     f"{c['gap']} {c['gap_ci']} |")
    open(os.path.join(a.out, "armA-table.md"), "w").write("\n".join(lines) + "\n")
    for m, i in report["inputs"].items():
        if i["missing"]:
            print(f"WARNING {m}: {i['missing']} of {i['planned']} planned ids have no output; rates use stored rows only")
        if i["labels_changed_by_current_patterns"]:
            print(f"NOTE {m}: {i['labels_changed_by_current_patterns']} labels differ from run time (patterns {PATTERNS_VERSION})")
    print(json.dumps(report["gonogo"], indent=1))


if __name__ == "__main__":
    main()
