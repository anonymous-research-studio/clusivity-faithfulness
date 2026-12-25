#!/usr/bin/env python3
"""Build Arm A item pools and a DRAFT pilot sample from OPUS TED2020 v1. Free; no network.

Reads data/ted/moses_en-<lang>.txt/ (sentence-aligned text, one blank line between talks) and
data/ted/xml_en-<lang>.xml (the alignment, which names each talk in the same order).

Outcome of a translation (human or system), from src/clusivity/patterns.py:
  E (exclusive form only), I (inclusive form only), both, neither.
Key: (talk id, English sentence), so the same English line in two talks is two items.

Eligibility (F1, Dec 10; the same rule for systems and partner translators):
  - the target-language translator used exactly one form (E or I): that is the gold;
  - at least one partner translation of the same talk and sentence exists
    (id <- vi, vi <- id, te/mr/ta <- id and vi), whatever its outcome.
A partner translation then gets one of the four outcomes, exactly as a system output does, so
"both" and "neither" are possible for humans too. --pool marked keeps the earlier Dec 10 draft rule
(partner must have used one form); --pool consensus keeps only items where every partner agrees.

Outputs (all DRAFT until the PREREG freeze):
  data/derived/talks.<lang>.jsonl     English sentences per talk (context source; TED text, not committed)
  items/draft/pool.<lang>.jsonl       every gold-labelled item, with partner outcomes
  items/draft/armA-pilot.jsonl        class-balanced pilot sample
  items/draft/build-report.md         pool sizes, partner outcomes, sampling feasibility

usage: scripts/01_build_items.py [--per-class N (override)] [--talk-cap 5] [--pool partner|marked|consensus] [--seed 20261210]

Sample size (Dec 10 decisions): PER_CLASS below; Tamil and Malayalam added to Arm A on Dec 10.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from clusivity.patterns import PATTERNS_VERSION, classify, is_we_sentence  # noqa: E402

TED = os.path.join(ROOT, "data", "ted")
LANGS = ["id", "vi", "te", "mr", "ta", "ml"]
PILOT_LANGS = ["id", "vi", "te", "mr", "ta", "ml"]
PARTNERS = {"id": ["vi"], "vi": ["id"], "te": ["id", "vi"], "mr": ["id", "vi"], "ta": ["id", "vi"], "ml": ["id", "vi"]}
# items per class (Dec 10 decisions): 150 where the pool allows, 75 for the small pools
PER_CLASS = {"id": 150, "vi": 150, "mr": 150, "ta": 150, "te": 75, "ml": 75}
OPP = {"E": "I", "I": "E"}
PREV_N = 5


def load_talks(lang):
    """Return [{talk, en:[...], tgt:[...]}] in file order, checked against the XML alignment."""
    x = open(os.path.join(TED, f"xml_en-{lang}.xml"), encoding="utf-8").read()
    grps = re.findall(r'<linkGrp[^>]*fromDoc="en/(ted2020-\d+)\.xml\.gz"(.*?)</linkGrp>', x, re.S)
    nlinks = [len(re.findall(r"<link ", body)) for _, body in grps]
    d = os.path.join(TED, f"moses_en-{lang}.txt")
    with open(os.path.join(d, f"TED2020.en-{lang}.en"), encoding="utf-8") as fe, \
         open(os.path.join(d, f"TED2020.en-{lang}.{lang}"), encoding="utf-8") as ft:
        en_lines = fe.read().split("\n")
        tg_lines = ft.read().split("\n")
    talks, cur_en, cur_tg = [], [], []
    for e, t in zip(en_lines, tg_lines):
        if e.strip() == "" and t.strip() == "":
            if cur_en:
                talks.append((cur_en, cur_tg))
            cur_en, cur_tg = [], []
        else:
            cur_en.append(e.strip())
            cur_tg.append(t.strip())
    if cur_en:
        talks.append((cur_en, cur_tg))
    if len(talks) != len(grps):
        raise SystemExit(f"{lang}: {len(talks)} talk blocks in the text files but {len(grps)} in the XML")
    bad = sum(1 for (en, _), n in zip(talks, nlinks) if len(en) != n)
    if bad:
        raise SystemExit(f"{lang}: {bad} talks whose line count differs from the XML link count")
    return [{"talk": tid, "en": en, "tgt": tg} for (tid, _), (en, tg) in zip(grps, talks)]


def outcomes(talks, lang):
    """(talk, English) -> {idx, label in E/I/both/neither, tgt} for every English 'we' sentence.
    A key whose repeated occurrences in one talk get different outcomes is dropped."""
    out, conflict = {}, set()
    for t in talks:
        for i, (e, g) in enumerate(zip(t["en"], t["tgt"])):
            if not is_we_sentence(e):
                continue
            k = (t["talk"], e)
            c = classify(lang, g)
            if k in out and out[k]["label"] != c:
                conflict.add(k)
            elif k not in out:
                out[k] = {"talk": t["talk"], "idx": i, "en": e, "label": c, "tgt": g}
    for k in conflict:
        out.pop(k, None)
    return out


def sample(pool, per_class, cap, seed):
    rng = random.Random(seed)
    items = sorted(pool, key=lambda r: (r["talk"], r["idx"]))
    rng.shuffle(items)
    taken, per_talk, n = [], Counter(), Counter()
    for r in items:
        if n[r["gold"]] >= per_class or (cap and per_talk[r["talk"]] >= cap):
            continue
        taken.append(r)
        per_talk[r["talk"]] += 1
        n[r["gold"]] += 1
    return taken, n


def partner_counts(rs, gold):
    """Outcome counts over partner translations of items with this gold: same/opposite/both/neither."""
    c = Counter()
    for r in rs:
        if r["gold"] != gold:
            continue
        for v in r["partners"].values():
            c["same" if v == gold else "opposite" if v == OPP[gold] else v] += 1
    return c


def fmt(c):
    com = c["same"] + c["opposite"]
    rate = f"{c['opposite']/com:.3f}" if com else "n/a"
    return f"{rate} | {c['same']} | {c['opposite']} | {c['both']} | {c['neither']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=0, help="override every language; 0 = PER_CLASS")
    ap.add_argument("--talk-cap", type=int, default=5, help="max items per talk per language; 0 = none")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--pool", choices=["partner", "marked", "consensus"], default="partner")
    a = ap.parse_args()

    talks, outc = {}, {}
    for lg in LANGS:
        talks[lg] = load_talks(lg)
        outc[lg] = outcomes(talks[lg], lg)

    os.makedirs(os.path.join(ROOT, "data", "derived"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "items", "draft"), exist_ok=True)
    for lg in LANGS:
        with open(os.path.join(ROOT, "data", "derived", f"talks.{lg}.jsonl"), "w", encoding="utf-8") as f:
            for t in talks[lg]:
                f.write(json.dumps({"talk": t["talk"], "en": t["en"]}, ensure_ascii=False) + "\n")

    pools = {}
    for lg in LANGS:
        rows = []
        for k, r in outc[lg].items():
            if r["label"] not in ("E", "I"):
                continue
            pl = {p: outc[p][k]["label"] for p in PARTNERS[lg] if k in outc[p]}
            marked = {p: v for p, v in pl.items() if v in ("E", "I")}
            rows.append({"talk": r["talk"], "idx": r["idx"], "en": r["en"], "gold": r["label"],
                         "human_tgt": r["tgt"], "lang": lg, "partners": pl,
                         "consensus": bool(pl) and all(v == r["label"] for v in pl.values())})
            rows[-1]["partner_marked"] = bool(marked)
        rows.sort(key=lambda r: (r["talk"], r["idx"]))
        for r in rows:
            r["id"] = f"A-{lg}-{r['talk'].split('-')[1]}-{r['idx']:04d}"
        pools[lg] = rows
        with open(os.path.join(ROOT, "items", "draft", f"pool.{lg}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def per_class(lg):
        return a.per_class or PER_CLASS[lg]

    def eligible(lg):
        rs = pools[lg]
        if a.pool == "consensus":
            return [r for r in rs if r["consensus"]]
        if a.pool == "marked":
            return [r for r in rs if r["partner_marked"]]
        return [r for r in rs if r["partners"]]

    rep = ["# Item build report (DRAFT, not frozen)\n",
           f"Patterns: `{PATTERNS_VERSION}`. Seed {a.seed}. Per class {a.per_class or PER_CLASS}. Talk cap {a.talk_cap or 'none'}. "
           f"Pool rule: `{a.pool}` (F1: target translator used one form; at least one partner translation exists, any outcome).\n",
           "## Pools\n",
           "| Lang | Talks | Target used one form | Excl share | With a partner translation | Partner used one form | Consensus |",
           "|---|---|---|---|---|---|---|"]
    for lg in LANGS:
        rs = pools[lg]
        rep.append(f"| {lg} | {len(talks[lg])} | {len(rs)} | {sum(r['gold']=='E' for r in rs)/max(1,len(rs)):.3f} | "
                   f"{sum(bool(r['partners']) for r in rs)} | {sum(r['partner_marked'] for r in rs)} | {sum(r['consensus'] for r in rs)} |")

    rep += ["\n## Partner translators on the whole pool (one row per target direction; counts are partner translations)\n",
            "Opposite rate = opposite / (same + opposite). Both and neither are excluded from the rate and shown beside it.\n",
            "| Lang | Gold | Partner opposite rate | Same | Opposite | Both | Neither |", "|---|---|---|---|---|---|---|"]
    for lg in LANGS:
        for g in ("E", "I"):
            rep.append(f"| {lg} | {g} | " + fmt(partner_counts(eligible(lg), g)) + " |")

    rep += [f"\n## Pilot sampling feasibility ({a.pool} pool, class-balanced)\n",
            "| Lang | Cap 1 | Cap 2 | Cap 3 | Cap 5 | No cap |", "|---|---|---|---|---|---|"]
    for lg in PILOT_LANGS:
        cells = []
        for cap in (1, 2, 3, 5, 0):
            _, n = sample(eligible(lg), per_class(lg), cap, a.seed)
            cells.append(f"E {n['E']} / I {n['I']}")
        rep.append(f"| {lg} | " + " | ".join(cells) + " |")

    pilot, short = [], []
    for lg in PILOT_LANGS:
        taken, n = sample(eligible(lg), per_class(lg), a.talk_cap, a.seed)
        if n["E"] < per_class(lg) or n["I"] < per_class(lg):
            short.append(f"{lg}: E {n['E']} / I {n['I']}")
        pilot += taken
    pilot.sort(key=lambda r: r["id"])

    rep += ["\n## Partner translators on the sampled items (the human comparison for the pilot)\n",
            "| Lang | Gold | Items | Talks | Partner opposite rate | Same | Opposite | Both | Neither |",
            "|---|---|---|---|---|---|---|---|---|"]
    for lg in PILOT_LANGS:
        for g in ("E", "I"):
            rs = [r for r in pilot if r["lang"] == lg and r["gold"] == g]
            rep.append(f"| {lg} | {g} | {len(rs)} | {len({r['talk'] for r in rs})} | " + fmt(partner_counts(rs, g)) + " |")

    tl = {lg: {t["talk"]: t["en"] for t in talks[lg]} for lg in LANGS}
    ctx = defaultdict(list)
    for r in pilot:
        en = tl[r["lang"]][r["talk"]]
        ctx["sentence"].append(len(r["en"]))
        ctx["prev5"].append(sum(len(s) + 1 for s in en[max(0, r["idx"] - PREV_N):r["idx"] + 1]))
        ctx["talk"].append(sum(len(s) + 1 for s in en[:r["idx"] + 1]))
    rep += ["\n## Pilot sample\n", f"{len(pilot)} items; shortfalls: {', '.join(short) or 'none'}.\n",
            "| Context | Mean chars | Max chars |", "|---|---|---|"]
    for k, v in ctx.items():
        rep.append(f"| {k} | {sum(v)/len(v):.0f} | {max(v)} |")

    p = os.path.join(ROOT, "items", "draft", "armA-pilot.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        for r in pilot:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    rep.append(f"\n`armA-pilot.jsonl` sha256 `{h}` (draft; the freeze records its own fingerprint).")
    with open(os.path.join(ROOT, "items", "draft", "build-report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
