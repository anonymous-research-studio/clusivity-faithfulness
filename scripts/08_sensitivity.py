#!/usr/bin/env python3
"""POST HOC sensitivity analyses of the scoring (Dec 12, 2026, after the claims audit). Free; no API calls.

The primary analysis is unchanged: scripts/03_score.py, 07_secondary.py and x_reasoning_score.py with the
frozen patterns p4. This script reruns those same scripts, unmodified, with one scoring choice swapped:

  p5         patterns p5 (src/clusivity/patterns_p5.py: NFC normalization plus AI-proposed, unchecked forms)
             for model outputs, the gold
             (TED translator's sentence) and the partner translations. The item set stays fixed; an item
             whose gold is no longer the same single form under p5 is dropped and counted.
  lastdraft  patterns p4; a model reply that corrects itself ("Wait, ... Final: ...") is scored on its
             last draft instead of the whole reply. Gold and partners unchanged.
  p5+lastdraft  both.

Outputs: results/sensitivity/<variant>/{scores.json, gonogo.json, armA-table.md, secondary.json,
reasoning.json} and results/sensitivity/summary.json (relabel counts, verdicts, headline deltas against
the primary results). The thinking split (06_make_numbers.py) is recomputed here the same way.

usage: scripts/08_sensitivity.py            run all variants
       scripts/08_sensitivity.py --scan     list candidate missed forms in p4 "neither" outputs
"""
import argparse
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import runlib  # noqa: E402
from clusivity import patterns as P4  # noqa: E402
from clusivity import patterns_p5 as P5  # noqa: E402

OUT = ROOT / "results/sensitivity"
STUDY = ROOT / "results/study"
ITEMS = ROOT / "items/draft/armA-pilot.jsonl"
MODELS = ["claude-sonnet-5-5", "claude-opus-5-5"]
LATIN = {"id", "vi"}
SCRIPT = {"te": "ఀ-౿", "ta": "஀-௿", "mr": "ऀ-ॿ", "ml": "ഀ-ൿ"}
# A line of commentary in a reply (the model talking about its translation, in English or Indonesian).
META = re.compile(r"\b(wait|let me|final|better|hmm|actually|cleaner|correction|koreksi|refine|instruction|"
                  r"translation of|version|phrasing|omitted|produce)\b", re.I)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def has_target(lang, s):
    if lang in LATIN:
        return bool(s.strip()) and not META.search(s)
    return bool(re.search(f"[{SCRIPT[lang]}]", s))


def last_draft(lang, text):
    """(text to score, flagged). Flagged when the reply holds a commentary line; then the last draft is the
    last line with target-language text, or the target text after the last ':' of a commentary line."""
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if len(lines) < 2 or not any(META.search(x) for x in lines):
        return text, False
    for x in reversed(lines):
        if META.search(x):
            tail = x.rsplit(":", 1)[-1].strip().strip('"“”\'')
            if ":" in x and has_target(lang, tail) and not META.search(tail):
                return tail, True
            continue
        if has_target(lang, x):
            return x, True
    return text, True


def make_classify(base, lastdraft, flags):
    def classify(lang, text):
        if lastdraft:
            text, f = last_draft(lang, text)
            if f:
                flags[lang] += 1
        return base(lang, text)
    return classify


def relabel_items(base, stats):
    """Item set fixed; gold and partner labels recomputed with `base` from the TED text."""
    items = list(runlib.rows(ITEMS))
    if base is P4.classify:
        return items
    b = load("build", ROOT / "scripts/01_build_items.py")
    b.classify = base
    partner_out = {}
    for pl in ("id", "vi"):
        partner_out[pl] = b.outcomes(b.load_talks(pl), pl)
    keep = []
    for it in items:
        g = base(it["lang"], it["human_tgt"])
        if g != it["gold"]:
            stats["gold_changed"][f"{it['lang']}:{it['gold']}->{g}"] += 1
            continue
        new = {}
        for pl, old in it["partners"].items():
            o = partner_out[pl].get((it["talk"], it["en"]))
            lab = o["label"] if o else old
            stats["partner_missing_key"][pl] += o is None
            if lab != old:
                stats["partner_changed"][f"{pl}:{old}->{lab}"] += 1
            new[pl] = lab
        it = dict(it, partners=new)
        it["consensus"] = all(v == it["gold"] for v in new.values())
        keep.append(it)
    stats["items_kept"] = len(keep)
    return keep


def run_variant(name, base, lastdraft):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    stats = {"gold_changed": Counter(), "partner_changed": Counter(), "partner_missing_key": Counter(),
             "lastdraft_flagged": Counter()}
    items = relabel_items(base, stats)
    real_rows = runlib.rows

    def rows(p):
        return items if Path(p) == ITEMS else real_rows(p)

    cls = make_classify(base, lastdraft, stats["lastdraft_flagged"])
    for mod_name, path, argv in (
            ("score", "03_score.py", ["--stage", "main", "--models", *MODELS, "--out", str(d)]),
            ("secondary", "07_secondary.py", ["--out", str(d / "secondary.json")]),
            ("reasoning", "x_reasoning_score.py", ["--out", str(d / "reasoning.json")])):
        m = load(mod_name, ROOT / "scripts" / path)
        m.classify, m.rows = cls, rows
        sys.argv = [path, *argv]
        stats["lastdraft_flagged"].clear()
        m.main()
        if mod_name == "score":
            flagged_main = dict(stats["lastdraft_flagged"])
    stats["lastdraft_flagged"] = flagged_main
    stats["commitment_by_target"] = commitment(items, json.loads((d / "scores.json").read_text()))
    stats["thinking_split"] = thinking_split(cls)
    return {k: dict(v) if isinstance(v, Counter) else v for k, v in stats.items()}


def commitment(items, scores):
    """As the commitment figure in 06_make_numbers.py: share (%) of translations into Indonesian and Vietnamese
    with one form, both or neither; models at full-talk context, humans = partner translations into that language."""
    res = {}
    for code in ("id", "vi"):
        g = {}
        for m in MODELS:
            c = Counter()
            for r in scores["armA"]:
                if r["model"] == m and r["ctx"] == "talk" and r["lang"] == code:
                    for k in ("same", "opposite", "both", "neither"):
                        c[k] += r["system"][k]
            g[m] = {"one": c["same"] + c["opposite"], "both": c["both"], "neither": c["neither"]}
        c = Counter(it["partners"][code] for it in items if code in it["partners"])
        g["human"] = {"one": c["E"] + c["I"], "both": c["both"], "neither": c["neither"]}
        res[code] = {who: {k: round(100 * v / sum(x.values()), 1) for k, v in x.items()} | {"n": sum(x.values())}
                     for who, x in g.items()}
    return res


def thinking_split(cls):
    """As scripts/06_make_numbers.py: Arm B one-form outputs over the five runs, by reported thinking tokens."""
    usage = runlib.rows(STUDY / "usage.jsonl")
    conds = {"main-sonnet-high": ("main", "resources/settings/claude-sonnet-5-5.json"),
             "main-opus-medium": ("main", "resources/settings/claude-opus-5-5.json"),
             "sonnet-high-repeat": ("pilot", "resources/settings/x-reasoning/sonnet-high-repeat.json"),
             "opus-low": ("pilot", "resources/settings/x-reasoning/opus-low.json"),
             "sonnet-max": ("pilot", "resources/settings/x-reasoning/sonnet-max.json")}
    split = Counter()
    for key, (stage, sf) in conds.items():
        s = json.loads((ROOT / sf).read_text())
        out = [r for r in runlib.rows(runlib.output_folder(STUDY, stage, s) / "outputs.jsonl") if r["id"].startswith("B-")]
        hs = {r["settings_hash"] for r in out}
        th = {u["id"]: (u["usage"].get("output_tokens_details") or {}).get("thinking_tokens", 0) or 0
              for u in usage if u.get("settings_hash") in hs and "batch_id" in u}
        for r in out:
            lab = cls(r["id"].split("|")[1], r["answer"]["translation"])
            if lab in ("E", "I"):
                t = "yes" if th.get(r["id"], 0) > 0 else "no"
                split[(t, "opp" if lab != r["answer"]["gold"] else "same")] += 1
                split[(key, t, "opp" if lab != r["answer"]["gold"] else "same")] += 1
    res = {}
    for t in ("yes", "no"):
        o, s_ = split[(t, "opp")], split[(t, "same")]
        res[f"thinking_{t}"] = dict(opposite=o, one_form=o + s_, rate=round(o / (o + s_), 4) if o + s_ else None)
        o, s_ = split[("opus-low", t, "opp")], split[("opus-low", t, "same")]
        res[f"opus_low_thinking_{t}"] = dict(opposite=o, one_form=o + s_)
    return res


def headline(d):
    """Numbers the paper states, from one variant's outputs."""
    sc = json.loads((d / "scores.json").read_text())
    sec = json.loads((d / "secondary.json").read_text())
    rs = json.loads((d / "reasoning.json").read_text())
    full = [c for c in sc["armA"] if c["ctx"] == "talk"]
    gaps = [(c["model"], c["lang"], c["gold"], c["gap"], c["gap_ci"]) for c in full]
    h = {"verdict": sc["gonogo"]["verdict"],
         "arm_a_counts": sc["gonogo"]["arm_a"]["counts"],
         "h2_primary": sc["gonogo"]["h2"]["primary: both cue directions, pairs P11-P50"]["status"],
         "max_full_talk_gap": max(g[3] for g in gaps if g[3] is not None),
         "max_full_talk_gap_upper": max(g[4][1] for g in gaps if g[4][1] is not None),
         "min_full_talk_gap": min(g[3] for g in gaps if g[3] is not None),
         "max_gap_any_context": max(c["gap"] for c in sc["armA"] if c["gap"] is not None),
         "armB_primary": {f"{c['model']}|{c['lang']}|{c['cue']}": [c["opposite"], c["one_form"], c["both"], c["neither"]]
                          for c in sc["armB"] if c["set"] == "primary P11-P50"},
         "armB_all_rate": {}}
    for m in MODELS:
        cs = [c for c in sc["armB"] if c["model"] == m and c["set"] == "all P01-P50"]
        o, n = sum(c["opposite"] for c in cs), sum(c["one_form"] for c in cs)
        h["armB_all_rate"][m] = [o, n, round(o / n, 4) if n else None]
    pooled = {}
    for m in MODELS:
        for g in ("E", "I"):
            for ctx in ("sentence", "prev5", "talk"):
                cs = [c for c in sc["armA"] if c["model"] == m and c["gold"] == g and c["ctx"] == ctx]
                o = sum(c["system"]["opposite"] for c in cs)
                n = o + sum(c["system"]["same"] for c in cs)
                pooled[f"{m}|{g}|{ctx}"] = [o, n, round(o / n, 4) if n else None]
    h["armA_pooled_rate"] = pooled
    h["reasoning_rates"] = {k: (v.get("pooled") or {}).get("rate") for k, v in rs.get("conditions", {}).items()}
    h["reasoning_p"] = {k: v.get("p_exact") for k, v in rs.get("paired", {}).items()}
    h["secondary_keys"] = sorted(sec)
    return h


def nfc_scan():
    """Per language: TED 'we' sentences not in Unicode NFC, and p4 labels that change when the text is normalized."""
    import unicodedata
    b = load("build", ROOT / "scripts/01_build_items.py")
    res = {}
    for lang in ("id", "vi", "mr", "ta", "te", "ml"):
        o = b.outcomes(b.load_talks(lang), lang)
        ch = Counter()
        for v in o.values():
            n = P4.classify(lang, unicodedata.normalize("NFC", v["tgt"]))
            if n != v["label"]:
                ch[f"{v['label']}->{n}"] += 1
        res[lang] = dict(we_sentences=len(o), not_nfc=sum(not unicodedata.is_normalized("NFC", v["tgt"]) for v in o.values()),
                         p4_label_changes_under_nfc=dict(ch))
    return res


def vi_neither_split():
    """Human translations into Vietnamese (partner translations, as in the commitment figure): share using neither
    form under p4, under p4 with NFC normalization only, under p5 without bare 'ta', and under p5."""
    import unicodedata
    b = load("build", ROOT / "scripts/01_build_items.py")
    o = b.outcomes(b.load_talks("vi"), "vi")
    ta = P5.ADDED["vi"][1][0]

    def no_ta(t):
        t = unicodedata.normalize("NFC", t)
        ex, inc = P5.PATTERNS["vi"]
        inc = [p for p in inc if p is not ta]
        he, hi = any(p.search(t) for p in ex), any(p.search(t) for p in inc)
        return "both" if he and hi else "E" if he else "I" if hi else "neither"
    fns = {"p4": lambda t: P4.classify("vi", t), "nfc_only": lambda t: P4.classify("vi", unicodedata.normalize("NFC", t)),
           "p5_without_bare_ta": no_ta, "p5": lambda t: P5.classify("vi", t)}
    texts = [o[(it["talk"], it["en"])]["tgt"] for it in runlib.rows(ITEMS) if "vi" in it["partners"]]
    res = {}
    for k, f in fns.items():
        c = Counter(f(t) for t in texts)
        res[k] = dict(n=len(texts), neither=c["neither"], percent=round(100 * c["neither"] / len(texts), 1))
    return res


def scan():
    """Words in p4 'neither' model outputs that start like a first-person plural form."""
    stems = {"te": r"(మే|మా|మన|మమ)", "ta": r"(நா|நம|எங|எம)", "mr": r"(आम|आप)", "ml": r"(ഞങ്ങ|നമ|നാം)",
             "id": r"(kami|kita)", "vi": r"(chúng|bọn|tụi|mình|ta$)"}
    word = re.compile(r"[^\s\.,;:!?\"'“”‘’()\[\]«»—–-]+")
    found = defaultdict(Counter)
    for f in list(STUDY.glob("main/*/*/outputs.jsonl")) + list(STUDY.glob("pilot/*/*/outputs.jsonl")):
        for r in runlib.rows(f):
            p = r["id"].split("|")
            lang = p[0].split("-")[1] if p[0].startswith("A-") else p[1]
            t = (r.get("answer") or {}).get("translation") or ""
            if P4.classify(lang, t) == "neither":
                for w in word.findall(t):
                    if re.match(stems[lang], w, re.I):
                        found[lang][w] += 1
    print(json.dumps({k: v.most_common(20) for k, v in found.items()}, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    a = ap.parse_args()
    if a.scan:
        return scan()
    summary = {"note": "POST HOC sensitivity analyses (Dec 12, 2026); primary results are results/main and "
                       "results/reasoning/results.json, scored with the frozen patterns p4.",
               "patterns": {"primary": P4.PATTERNS_VERSION, "p5": P5.PATTERNS_VERSION}, "variants": {}}
    for name, base, ld in (("p5", P5.classify, False), ("lastdraft", P4.classify, True), ("p5+lastdraft", P5.classify, True)):
        stats = run_variant(name, base, ld)
        summary["variants"][name] = dict(stats=stats, headline=headline(OUT / name))
    summary["nfc_scan"] = nfc_scan()
    summary["vi_human_neither_split"] = vi_neither_split()
    # primary, recomputed through the same path (must equal results/main): a self-check of this script
    stats = run_variant("primary-replay", P4.classify, False)
    summary["variants"]["primary-replay"] = dict(stats=stats, headline=headline(OUT / "primary-replay"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
