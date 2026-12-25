#!/usr/bin/env python3
"""Write the paper's numbers and tables from the result files. Free; no API calls.

Writes paper/numbers.tex (one macro per number), paper/numbers.md (meaning and source of
each), paper/tables/*.tex. Rerun after any rescoring:
    python3 -B scripts/06_make_numbers.py [--outdir DIR]
Inputs: results/main/scores.json and gonogo.json (scripts/03_score.py, main stage), results/reasoning/
results.json (scripts/x_reasoning_score.py), items/draft/pool.*.jsonl, items/native-checks.json, the main-stage
and reasoning-test outputs and the study usage ledger; Stage 3: results/stage3/{scores,extra,native-checks}.json.
"""
import difflib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MS = ROOT / "paper"
if "--outdir" in sys.argv:  # write every output under another folder (used by the revision gate's regen check)
    MS = Path(sys.argv[sys.argv.index("--outdir") + 1]).resolve()
    MS.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from runlib import output_folder, rows  # noqa: E402
from paired_contexts import analyze, encode  # noqa: E402
from x_reasoning_score import pair_ci  # noqa: E402
from clusivity.patterns import classify  # noqa: E402

LANGS = [("id", "Indonesian"), ("vi", "Vietnamese"), ("mr", "Marathi"), ("ta", "Tamil"), ("te", "Telugu"),
         ("ml", "Malayalam")]
MODEL = {"claude-sonnet-5-5": "Sonnet 5.5", "claude-opus-5-5": "Opus 5.5"}
STUDY = ROOT / "results/study"
macros, meta = [], []


def exact_rates(obj):
    """Replace every stored 'rate' (rounded to 4 decimals by the scorers) with the exact share from its counts,
    so each displayed value is rounded once. Rows without opposite/one_form or same/opposite counts are left as stored."""
    if isinstance(obj, dict):
        if "rate" in obj and isinstance(obj.get("opposite"), int):
            n = obj["one_form"] if isinstance(obj.get("one_form"), int) else (obj["same"] + obj["opposite"] if isinstance(obj.get("same"), int) else None)
            if n:
                obj["rate"] = obj["opposite"] / n
        for v in obj.values():
            exact_rates(v)
    elif isinstance(obj, list):
        for v in obj:
            exact_rates(v)
    return obj


def load_json(path):
    return exact_rates(json.loads(Path(path).read_text()))


def put(name, value, meaning, source):
    assert name.isalpha(), name
    macros.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    meta.append(f"| `\\{name}` | {value} | {meaning} | `{source}` |")


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def pts(x):  # signed percentage points, LaTeX minus (no negative zero)
    s = f"{100 * x + 0.0:+.1f}"
    s = "$\\pm$0.0" if s in ("+0.0", "-0.0") else s
    return s.replace("-", "$-$").replace("+", "$+$")


def nz(x):  # two decimals, no negative zero
    return f"{x + 0.0:.2f}".replace("-0.00", "0.00")


def num(n):
    return f"{n:,}"


def cap(s):
    return s[0].upper() + s[1:]


scores = load_json(ROOT / "results/main/scores.json")
gonogo = load_json(ROOT / "results/main/gonogo.json")
xr = load_json(ROOT / "results/reasoning/results.json")
SRC_S, SRC_G, SRC_X = "results/main/scores.json", "results/main/gonogo.json", "results/reasoning/results.json"

# ---------- design ----------
main_items = rows(ROOT / "items/requests/claude-opus-5-5/main.jsonl")
A = [i for i in main_items if i["arm"] == "A" and i["ctx"] == "talk"]
put("nItemsA", num(len(A)), "Arm A items (each at three context levels)", "items/requests/*/main.jsonl")
put("nLangs", "six", "Arm A languages", "items/requests/*/main.jsonl")
put("nTalksA", num(len({(i["lang"], i["talk"]) for i in A})), "language-talk combinations in Arm A", "items/requests")
put("nPairs", "50", "Arm B context pairs", "items/draft/armB-context-pairs.jsonl")
put("nRequests", num(len(main_items)), "main-stage requests per model", "items/requests/*/main.jsonl")
put("perClassLarge", "150", "Arm A items per gold class in id, vi, mr, ta", "scripts/01_build_items.py")
put("perClassSmall", "75", "Arm A items per gold class in te, ml (pool limit)", "scripts/01_build_items.py")
put("nResamples", num(scores["bootstrap"]["resamples"]), "bootstrap resamples (by talk)", SRC_S)

# id-vi translator agreement over the whole pool (both used one form)
agree = n = 0
for r in rows(ROOT / "items/draft/pool.id.jsonl"):
    p = r.get("partners", {}).get("vi")
    if p in ("E", "I"):
        n += 1
        agree += p == r["gold"]
put("agreeIdVi", pct(agree / n), "Indonesian and Vietnamese TED translators: same form, % of sentences where both used one form",
    "items/draft/pool.id.jsonl")
put("nAgreeIdVi", num(n), "sentences in that agreement figure", "items/draft/pool.id.jsonl")

# native checks
nc = {c["id"]: c for c in json.loads((ROOT / "items/native-checks.json").read_text())["checks"]}
# results as recorded in items/native-checks.json (free text there; read by hand Dec 11 and kept here)
NATIVE = {"natTe": ("30", "te-armA-patterns"), "natMr": ("28", "mr-armA-patterns"), "natTa": ("30", "ta-armA-patterns"),
          "natMl": ("30", "ml-armA-patterns"), "natBTe": ("40", "te-armB-scoring"), "natBTa": ("39", "ta-armB-scoring")}
for k, (v, cid) in NATIVE.items():
    assert cid in nc and nc[cid]["status"] == "done" and f"{v} " in nc[cid]["result"][:30], (cid, nc.get(cid, {}).get("result", "")[:40])
    put(k, v, f"native check {cid}: rows read as correct (of 30 for Arm A, of 40 for Arm B; Marathi: the other 2 ambiguous, polite you)", "items/native-checks.json")
put("nNativeChecks", str(sum(c["status"] == "done" for c in nc.values())), "native-speaker checks recorded", "items/native-checks.json")

# ---------- Arm A ----------
arm = gonogo["arm_a"]
put("hOneRow", arm["row"], "H1 classification of the language set", SRC_G)
put("nBelowFive", str(arm["counts"]["below5"]), "languages with observed gap below +5 points in both directions", SRC_G)
uppers = [(r["gap_ci"][1], r["model"], r["lang"], r["gold"]) for r in scores["armA"] if r["ctx"] == "talk"]
hi = max(uppers)
put("maxUpper", f"{100 * hi[0]:.1f}", "largest upper 95% endpoint of any full-talk gap, both models (points)", SRC_S)
put("powerTen", "33", "simulated H1 power at a true 10-point gap, with model selection", "results/power-sim.md")

# The score file stores rates and gaps rounded to four decimals. For point
# estimates round just once, after using the counts for this model's item set.
def ted_rate(counts):
    return counts["opposite"] / (counts["same"] + counts["opposite"])


def ted_gap(row):
    return ted_rate(row["system"]) - ted_rate(row["partners"])


ted_rows = {(r["model"], r["lang"], r["ctx"], r["gold"]): r for r in scores["armA"]}
put("maxTedGap", pct(max(ted_gap(r) for r in scores["armA"] if r["ctx"] == "talk")),
    "Largest full-talk model minus human disagreement in percentage points", SRC_S)
rowsA = []
for code, name in LANGS:
    L = arm["languages"][code]
    m = L["selected_model"]
    E, I = (ted_rows[m, code, "talk", g] for g in "EI")
    rowsA.append(f"{name} & {MODEL[m]} & {pct(ted_rate(E['partners']))} & {pct(ted_rate(E['system']))} & {pts(ted_gap(E))} "
                 f"[{pts(E['gap_ci'][0])}, {pts(E['gap_ci'][1])}] & {pct(ted_rate(I['partners']))} & {pct(ted_rate(I['system']))} & "
                 f"{pts(ted_gap(I))} [{pts(I['gap_ci'][0])}, {pts(I['gap_ci'][1])}] \\\\")
    for d in ("E", "I"):
        put(f"gap{d}{cap(code)}", pts(ted_gap(ted_rows[m, code, "talk", d])), f"full-talk gap, {name}, direction {d}, selected model (points)", SRC_G)

# pooled context effect (all languages): system per model x ctx x gold; partners on Sonnet's full item set
pool = Counter()
for r in scores["armA"]:
    for k in ("same", "opposite"):
        pool[(r["model"], r["ctx"], r["gold"], k)] += r["system"][k]
        if r["model"] == "claude-sonnet-5-5" and r["ctx"] == "talk":
            pool[("partners", r["gold"], k)] += r["partners"][k]
for m, tag in (("claude-sonnet-5-5", "Son"), ("claude-opus-5-5", "Opu")):
    for ctx, ct in (("sentence", "Sent"), ("prev5", "Prev"), ("talk", "Talk")):
        for g in "EI":
            o, s = pool[(m, ctx, g, "opposite")], pool[(m, ctx, g, "same")]
            put(f"ctx{tag}{ct}{g}", pct(o / (o + s)), f"{MODEL[m]}, {ctx} context, direction {g}: opposite-form rate, all languages (%)", SRC_S)
for g in "EI":
    o, s = pool[("partners", g, "opposite")], pool[("partners", g, "same")]
    put(f"humPool{g}", pct(o / (o + s)), f"partner translators, direction {g}: opposite-form rate, all languages (%)", SRC_S)

# ---------- Arm B (H2) and reasoning test ----------
h2 = gonogo["h2"]["primary: both cue directions, pairs P11-P50"]
put("hTwoStatus", h2["status"], "H2 primary status", SRC_G)
for c in h2["cells"]:
    if c["model"] == "claude-sonnet-5-5":
        put(f"hTwoSon{cap(c['lang'])}{c['cue']}", pct(c["rate"], 0), f"Sonnet 5.5, {c['lang']}, cue {c['cue']}, P11-P50: opposite-form rate (%)", SRC_G)
for model, tag in (("claude-sonnet-5-5", "Son"), ("claude-opus-5-5", "Opu")):
    cells = [c for c in h2["cells"] if c["model"] == model]
    put(f"hTwo{tag}Opp", str(sum(c["opposite"] for c in cells)), f"{MODEL[model]} opposite forms, P11-P50, all cells", SRC_G)
    put(f"hTwo{tag}N", str(sum(c["one_form"] for c in cells)), f"{MODEL[model]} one-form outputs, P11-P50, all cells", SRC_G)

COND = [("main-sonnet-high", "Sonnet 5.5", "high", "first"), ("sonnet-high-repeat", "Sonnet 5.5", "high", "repeat"),
        ("sonnet-max", "Sonnet 5.5", "max", "test"), ("main-opus-medium", "Opus 5.5", "medium", "first"),
        ("opus-low", "Opus 5.5", "low", "test")]
rowsB = []
for key, model, eff, run in COND:
    c = xr["conditions"][key]
    p = c["pooled"]
    rowsB.append(f"{model} & {eff} & {run} & {p['opposite']}/{p['one_form']} & {pct(p['rate'])} & "
                 f"{c['calls_with_thinking']}/{c['calls_billed']} \\\\")
    tag = "".join(w.capitalize() for w in key.split("-"))
    put(f"xr{tag}Rate", pct(p["rate"]), f"{key}: Arm B opposite-form rate, all 50 pairs (%)", SRC_X)
    put(f"xr{tag}Think", str(c["calls_with_thinking"]), f"{key}: calls with thinking tokens (of {c['calls_billed']})", SRC_X)
pm = xr["paired"]
put("pMaxVsRepeat", "<0.0001" if pm["sonnet-max vs sonnet-high-repeat"]["p_exact"] < 1e-4 else pm["sonnet-max vs sonnet-high-repeat"]["p_exact"],
    "exact McNemar, Sonnet max vs Sonnet high repeat", SRC_X)
put("pLowVsMedium", f"{pm['opus-low vs main-opus-medium']['p_exact']:.3f}", "exact McNemar, Opus low vs Opus medium", SRC_X)
put("pRepeatVsMain", f"{pm['sonnet-high-repeat vs main-sonnet-high']['p_exact']:.2f}", "exact McNemar, Sonnet repeat vs main", SRC_X)

# within-run split by whether the call reported thinking tokens
usage = rows(STUDY / "usage.jsonl")
SET = {"main-sonnet-high": ("main", "resources/settings/claude-sonnet-5-5.json"),
       "main-opus-medium": ("main", "resources/settings/claude-opus-5-5.json"),
       "sonnet-high-repeat": ("pilot", "resources/settings/x-reasoning/sonnet-high-repeat.json"),
       "opus-low": ("pilot", "resources/settings/x-reasoning/opus-low.json"),
       "sonnet-max": ("pilot", "resources/settings/x-reasoning/sonnet-max.json")}
split = Counter()
claude_b = {}
for key, (stage, sf) in SET.items():
    s = json.loads((ROOT / sf).read_text())
    out = [r for r in rows(output_folder(STUDY, stage, s) / "outputs.jsonl") if r["id"].startswith("B-")]
    claude_b[key] = out
    hs = {r["settings_hash"] for r in out}
    th = {u["id"]: (u["usage"].get("output_tokens_details") or {}).get("thinking_tokens", 0) or 0
          for u in usage if u.get("settings_hash") in hs and "batch_id" in u}
    for r in out:
        lab = classify(r["id"].split("|")[1], r["answer"]["translation"])
        g = r["answer"]["gold"]
        if lab in ("E", "I"):
            t = "Yes" if th.get(r["id"], 0) > 0 else "No"
            split[(key, t, "opp" if lab != g else "same")] += 1
for t in ("Yes", "No"):
    o = sum(v for (k, tt, x), v in split.items() if tt == t and x == "opp")
    n_ = sum(v for (k, tt, x), v in split.items() if tt == t)
    put(f"think{t}Opp", str(o), f"Arm B one-form outputs {'with' if t == 'Yes' else 'without'} thinking, all five runs: opposite", "outputs + usage")
    put(f"think{t}N", str(n_), f"Arm B one-form outputs {'with' if t == 'Yes' else 'without'} thinking, all five runs", "outputs + usage")
    put(f"think{t}Rate", pct(o / n_), f"opposite-form rate, {'with' if t == 'Yes' else 'without'} thinking, all five runs (%)", "outputs + usage")
for t in ("Yes", "No"):
    o, s_ = split[("opus-low", t, "opp")], split[("opus-low", t, "same")]
    put(f"lowThink{t}Opp", str(o), f"Opus low, {'with' if t == 'Yes' else 'without'} thinking: opposite", "outputs + usage")
    put(f"lowThink{t}N", str(o + s_), f"Opus low, {'with' if t == 'Yes' else 'without'} thinking: one-form outputs", "outputs + usage")

# ---------- main-stage thinking, refusals ----------
for m, tag in (("claude-sonnet-5-5", "Son"), ("claude-opus-5-5", "Opu")):
    s = json.loads((ROOT / f"resources/settings/{m}.json").read_text())
    f = output_folder(STUDY, "main", s)
    hs = {r["settings_hash"] for r in rows(f / "outputs.jsonl")}
    u = [x for x in usage if x.get("settings_hash") in hs and "batch_id" in x]
    put(f"mainThink{tag}", num(sum(((x["usage"].get("output_tokens_details") or {}).get("thinking_tokens") or 0) > 0 for x in u)),
        f"{MODEL[m]} main-stage calls with thinking tokens", "results/study/usage.jsonl")
    put(f"mainCalls{tag}", num(len(u)), f"{MODEL[m]} main-stage billed calls", "results/study/usage.jsonl")
    put(f"refused{tag}", str(len({e['id'] for e in rows(f / 'errors.jsonl') if e.get('reason') == 'refusal'})),
        f"{MODEL[m]} items with no output after three refusals", "main errors.jsonl")

# ---------- copying check (Arm A outputs vs the target-language TED translation) ----------
items = {i["base_id"]: i for i in main_items}
sims = []
for m in MODEL:
    s = json.loads((ROOT / f"resources/settings/{m}.json").read_text())
    for r in rows(output_folder(STUDY, "main", s) / "outputs.jsonl"):
        if r["id"].startswith("A-"):
            ref = items[r["id"].rsplit("|", 1)[0]]["scripted_reply"].strip()
            sims.append(difflib.SequenceMatcher(None, ref, r["answer"]["translation"].strip()).ratio())
put("simMean", f"{sum(sims) / len(sims):.2f}", "mean character similarity (difflib ratio) of Arm A outputs to the TED translation", "main outputs")
put("simHighPct", pct(sum(x >= 0.9 for x in sims) / len(sims)), "% of Arm A outputs with similarity 0.9 or more", "main outputs")

# ---------- long paper: data table, secondary analyses, Arm B cells, appendix tables ----------
extra = {}  # file name -> rows
GOLDW = {"E": "E", "I": "I"}
# data table: pool and sample per language
dat = []
for code, name in LANGS:
    poolrows = [r for r in rows(ROOT / f"items/draft/pool.{code}.jsonl") if r.get("partners")]
    samp = [i for i in A if i["lang"] == code]
    ex = sum(r["gold"] == "E" for r in poolrows) / len(poolrows)
    dat.append(f"{name} & {num(len(poolrows))} & {pct(ex)} & {num(len(samp))} & {len({i['talk'] for i in samp})} \\\\")
    put(f"pool{cap(code)}", num(len(poolrows)), f"{name}: pool items with a partner translation", f"items/draft/pool.{code}.jsonl")
extra["data"] = dat

sec = load_json(ROOT / "results/main/secondary.json")
SRC_2 = "results/main/secondary.json"
tg = {"claude-sonnet-5-5": "Son", "claude-opus-5-5": "Opu"}
for r in sec["H3"]:
    if r["lang"] == "all":
        put(f"hThree{tg[r['model']]}", pts(r["diff"]), f"H3 pooled: rate(E) - rate(I), full talk, {r['model']} (points)", SRC_2)
        put(f"hThree{tg[r['model']]}CI", f"[{pts(r['ci'][0])}, {pts(r['ci'][1])}]", "its 95% interval", SRC_2)
MODELS_ = ["claude-sonnet-5-5", "claude-opus-5-5"]
for m in MODELS_:
    per = [r for r in sec["H3"] if r["model"] == m and r["lang"] != "all"]
    put(f"hThree{tg[m]}Pos", str(sum(r["diff"] > 0 for r in per)), f"H3: languages with rate(E) > rate(I), {m}", SRC_2)
    put(f"hThree{tg[m]}Sig", str(sum(r["ci"][0] > 0 for r in per)), f"H3: languages whose interval is above 0, {m}", SRC_2)
ctxrows = []
for m in MODELS_:
    for g in "EI":
        h = {r["contrast"]: r for r in sec["H4"] if r["model"] == m and r["lang"] == "all" and r["gold"] == g}
        sv = h["sentence - talk"]
        put(f"hFour{tg[m]}{g}", pts(-sv["diff"]), f"H4 pooled: rate(talk) - rate(sentence), direction {g}, {m} (points)", SRC_2)
        put(f"hFour{tg[m]}{g}CI", f"[{pts(-sv['ci'][1])}, {pts(-sv['ci'][0])}]", "its 95% interval", SRC_2)
        per = [r for r in sec["H4"] if r["model"] == m and r["lang"] != "all" and r["gold"] == g and r["contrast"] == "sentence - talk"]
        put(f"hFour{tg[m]}{g}Fall", str(sum(r["diff"] > 0 for r in per)), f"H4: languages where the rate falls, direction {g}, {m}", SRC_2)
        put(f"hFour{tg[m]}{g}Sig", str(sum(r["ci"][0] > 0 for r in per)), f"H4: languages where the fall's interval is above 0, direction {g}, {m}", SRC_2)
        rates = [pool[(m, c, g, "opposite")] / (pool[(m, c, g, "opposite")] + pool[(m, c, g, "same")]) for c in ("sentence", "prev5", "talk")]
        ctxrows.append(f"{MODEL[m]} & {g} & {pct(rates[0])} & {pct(rates[1])} & {pct(rates[2])} & {pts(-sv['diff'])} [{pts(-sv['ci'][1])}, {pts(-sv['ci'][0])}] \\\\")
ctxrows.extend([
    r"\midrule",
    r"\multicolumn{6}{@{}l@{}}{Human comparison rates were \humPoolE\% (E) and \humPoolI\% (I).} \\",
])
extra["context"] = ctxrows
for r in sec["commitment"]:
    k = {"claude-sonnet-5-5": "Son", "claude-opus-5-5": "Opu", "partners": "Hum"}[r["who"]]
    c = {"sentence": "Sent", "prev5": "Prev", "talk": "Talk", "n/a": ""}[r["ctx"]]
    put(f"commit{k}{c}", pct(r["rate"]), f"commitment rate (one form / all), {r['who']}, {r['ctx']} (%)", SRC_2)
    put(f"neither{k}{c}", pct(r["neither"] / r["n"]), f"share with neither form, {r['who']}, {r['ctx']} (%)", SRC_2)
# agreement (secondary): pooled over languages at full talk, weighted by items
for m in MODELS_:
    sel = [r for r in scores["armA_secondary"] if r["model"] == m and r["ctx"] == "talk"]
    n_ = sum(r["n"] for r in sel); cn = sum(r["consensus_n"] for r in sel)
    put(f"agree{tg[m]}", pct(sum(r["agreement"] * r["n"] for r in sel) / n_), f"agreement with gold, full talk, all items, {m} (%)", SRC_S)
    put(f"agreeCons{tg[m]}", pct(sum(r["consensus_agreement"] * r["consensus_n"] for r in sel) / cn), f"agreement on the consensus subset, {m} (%)", SRC_S)
    if m == MODELS_[0]:
        put("nConsensus", num(cn), "consensus-subset items (every partner agrees with the gold), Sonnet 5.5 set", SRC_S)
# Arm B cells: all pairs and the primary set
bc = []
for m in MODELS_:
    bc.append(r"\textit{" + MODEL[m] + r"} & & & & & \\")
    for lang in ("te", "ta"):
        for cue in ("I", "E"):
            a_ = next(r for r in scores["armB"] if r["model"] == m and r["lang"] == lang and r["cue"] == cue and r["set"] == "all P01-P50")
            p_ = next(r for r in scores["armB"] if r["model"] == m and r["lang"] == lang and r["cue"] == cue and r["set"] == "primary P11-P50")
            bc.append(f"{dict(te='Telugu', ta='Tamil')[lang]} & {dict(I='included', E='excluded')[cue]} & "
                      f"{a_['opposite']}/{a_['one_form']} & {a_['both']} & {a_['neither']} & {p_['opposite']}/{p_['one_form']} \\\\")
extra["armBcells"] = bc
pp = [r for r in scores["armB_pairs"] if r["set"] == "all P01-P50"]
for r in pp:
    put(f"pairsFollow{tg[r['model']]}{cap(r['lang'])}", str(r.get("follows cue", 0)), f"pairs whose two translations both follow the cue, {r['model']}, {r['lang']}", SRC_S)
    put(f"pairsSame{tg[r['model']]}{cap(r['lang'])}", str(r.get("same form for both cues (E)", 0) + r.get("same form for both cues (I)", 0)),
        f"pairs whose two translations use the same form for both cues, {r['model']}, {r['lang']}", SRC_S)
    put(f"pairsRev{tg[r['model']]}{cap(r['lang'])}", str(r.get("reversed", 0)), f"pairs whose two translations both reverse the cue, {r['model']}, {r['lang']}", SRC_S)
    put(f"pairsOther{tg[r['model']]}{cap(r['lang'])}", str(r.get("both or neither in at least one", 0) + r.get("incomplete", 0)),
        f"pairs with both or neither forms (or a missing output) in at least one translation, {r['model']}, {r['lang']}", SRC_S)
# example pairs (Arm B, English only)
pairs = {p["id"]: p for p in rows(ROOT / "items/draft/armB-context-pairs.jsonl")}
ex = []
for pid, scene in (("P01", "Train"), ("P02", "Hike"), ("P03", "Match")):
    for g in ("I", "E"):
        q = pairs[f"B-{pid}-{g}"]
        ex.append(f"{scene} & {dict(I='included', E='excluded')[g]} & {q['cue']} & {q['en'] if g == 'I' else '(same)'} \\\\")
extra["pairs"] = ex
put("nPairTypeYouAndI", str(sum(1 for p in pairs.values() if p["cue_type"] == "pair")), "inclusive cues of the 'You and I ...' type", "items/draft/armB-context-pairs.jsonl")
# appendix: full Arm A cells
for m in MODELS_:
    rws = []
    for code, name in LANGS:
        for ctx in ("sentence", "prev5", "talk"):
            for g in "EI":
                r = next(x for x in scores["armA"] if x["model"] == m and x["lang"] == code and x["ctx"] == ctx and x["gold"] == g)
                sy = r["system"]
                rws.append(f"{name} & {dict(sentence='sentence', prev5='5 prev.', talk='full talk')[ctx]} & {g} & {sy['same']} & {sy['opposite']} & {sy['both']} & {sy['neither']} & "
                           f"{pct(ted_rate(sy))} [{pct(sy['ci'][0])}, {pct(sy['ci'][1])}] & {pts(ted_gap(r))} [{pts(r['gap_ci'][0])}, {pts(r['gap_ci'][1])}] \\\\")
    extra[f"app_{tg[m]}"] = rws
hum = []
for code, name in LANGS:
    for g in "EI":
        r = next(x for x in scores["armA"] if x["model"] == "claude-sonnet-5-5" and x["lang"] == code and x["ctx"] == "talk" and x["gold"] == g)
        pr = r["partners"]
        hum.append(f"{name} & {g} & {pr['translations']} & {pr['same']} & {pr['opposite']} & {pr['both']} & {pr['neither']} & {pct(ted_rate(pr))} [{pct(pr['ci'][0])}, {pct(pr['ci'][1])}] \\\\")
extra["app_partners"] = hum
h34 = []
for m in MODELS_:
    for code, name in LANGS:
        h3 = next(r for r in sec["H3"] if r["model"] == m and r["lang"] == code)
        f = {g: next(r for r in sec["H4"] if r["model"] == m and r["lang"] == code and r["gold"] == g and r["contrast"] == "sentence - talk") for g in "EI"}
        h34.append(f"{MODEL[m]} & {name} & {pts(h3['diff'])} [{pts(h3['ci'][0])}, {pts(h3['ci'][1])}] & "
                   + " & ".join(f"{pts(-f[g]['diff'])} [{pts(-f[g]['ci'][1])}, {pts(-f[g]['ci'][0])}]" for g in "EI") + " \\\\")
extra["app_h3h4"] = h34


# ---------- long paper, round 2: Arm A by thinking, Arm B by cue type, H4 figure data ----------
at = [r for r in sec["armA_thinking"] if "thinking" in r]
for g in "EI":
    for t, tt in ((True, "Yes"), (False, "No")):
        r = next(x for x in at if x["model"] == "claude-opus-5-5" and x["ctx"] == "all" and x["gold"] == g and x["thinking"] is t)
        put(f"aThink{tt}{g}", pct(r["rate"]), f"Opus 5.5, Arm A all contexts, direction {g}, {'with' if t else 'without'} thinking: opposite-form rate (%)", SRC_2)
        put(f"aThink{tt}{g}N", num(r["same"] + r["opposite"]), "its one-form outputs", SRC_2)
sh = {(r["model"], r["ctx"]): r for r in sec["armA_thinking"] if "share_thinking" in r}
for c, cc in (("sentence", "Sent"), ("prev5", "Prev"), ("talk", "Talk")):
    put(f"opuThinkShare{cc}", pct(sh[("claude-opus-5-5", c)]["share_thinking"], 0), f"Opus 5.5 Arm A calls with thinking, {c} context (%)", SRC_2)
put("sonThinkA", str(sum(round(sh[("claude-sonnet-5-5", c)]["share_thinking"] * sh[("claude-sonnet-5-5", c)]["calls"]) for c in ("sentence", "prev5", "talk"))),
    "Sonnet 5.5 Arm A calls with thinking (of 4,500)", SRC_2)

# Arm B by cue type: Sonnet 5.5 at high effort, main run and repeat pooled
GROUP = {"pair": ("I", "``You and I \\ldots''"), "co-present": ("I", "shared situation or relationship"), "relation": ("I", "shared situation or relationship"),
         "same-side": ("I", "shared situation or relationship"),
         "listener-role": ("E", "listener in another role"), "others+listener-role": ("E", "listener in another role"),
         "listener-elsewhere": ("E", "listener elsewhere or outside"), "others+listener-elsewhere": ("E", "listener elsewhere or outside"),
         "listener-outsider": ("E", "listener elsewhere or outside"), "opposing-side": ("E", "listener elsewhere or outside")}
from collections import defaultdict as _dd
bt = {"main-sonnet-high": _dd(Counter), "sonnet-high-repeat": _dd(Counter)}
for key in bt:
    stage, sf = SET[key]
    st = json.loads((ROOT / sf).read_text())
    for r in rows(output_folder(STUDY, stage, st) / "outputs.jsonl"):
        if not r["id"].startswith("B-"):
            continue
        q = pairs[r["id"].split("|")[0]]
        lab = classify(r["id"].split("|")[1], r["answer"]["translation"])
        o = "same" if lab == q["gold"] else "opp" if lab in ("E", "I") else "other"
        bt[key][GROUP[q["cue_type"]]][o] += 1
ct = []
for (g, name) in sorted(bt["main-sonnet-high"], key=lambda k: (k[0] != "I", k[1])):
    cells_ = []
    for key in ("main-sonnet-high", "sonnet-high-repeat"):
        c = bt[key][(g, name)]
        cells_.append(f"{c['opp']}/{c['same'] + c['opp']}")
    ct.append(f"{dict(I='included', E='excluded')[g]} & {name} & " + " & ".join(cells_) + " \\\\")
extra["cuetype"] = ct
yi = bt["main-sonnet-high"][("I", "``You and I \\ldots''")]
put("youAndIOpp", str(yi["opp"]), "Sonnet 5.5 (high, main run): opposite forms after 'You and I ...' cues", "outputs")
put("youAndIN", str(yi["same"] + yi["opp"]), "its one-form outputs", "outputs")
put("youAndIRate", pct(yi["opp"] / (yi["same"] + yi["opp"])), "its rate (%)", "outputs")

# figure data: H4 per language (talk - sentence), points, with interval
order = [c for c, _ in LANGS]
for m in MODELS_:
    for g in "EI":
        lines_ = ["y diff lo hi"]
        for k, code in enumerate(order):
            f = next(r for r in sec["H4"] if r["model"] == m and r["lang"] == code and r["gold"] == g and r["contrast"] == "sentence - talk")
            d, lo, hi = -100 * f["diff"], -100 * f["ci"][1], -100 * f["ci"][0]
            lines_.append(f"{len(order) - k} {d:.2f} {d - lo:.2f} {hi - d:.2f}")
        (MS / "tables").mkdir(exist_ok=True)
        (MS / f"tables/fig_h4_{tg[m]}_{g}.dat").write_text("\n".join(lines_) + "\n")

# Native-speaker reading (an author) plus AI review (ChatGPT) of Sonnet's flagged Telugu contradictions: items/checks/te-armB-contradictions.filled.md
import re as _re
_cells = [[c.strip() for c in l.strip("|").split("|")] for l in (ROOT / "items/checks/te-armB-contradictions.filled.md").read_text().splitlines()
          if _re.match(r"\| \d+ \|", l)]
_yes = [c for c in _cells if c[-1].lower().startswith("yes")]
SRC_R = "items/checks/te-armB-contradictions.filled.md (native reading + ChatGPT)"
put("revN", str(len(_cells)), "Sonnet 5.5 Telugu Arm B outputs flagged as contradicting the cue, reviewed", SRC_R)
put("revYes", str(len(_yes)), "of those, confirmed as the opposite form by the native reading and the AI review", SRC_R)
put("revInclAfterExcl", str(sum(c[4] == "excludes" for c in _yes)), "confirmed: inclusive form after an exclusive cue", SRC_R)
put("revExclAfterIncl", str(sum(c[4] == "includes" for c in _yes)), "confirmed: exclusive form after an inclusive cue", SRC_R)

# ---------- figure data (CSV) for academic-viz: manuscript/figures/data/ ----------
FD = MS / "figures/data"
FD.mkdir(parents=True, exist_ok=True)
L = dict(LANGS)
h1 = ["# Arm A, full-talk context: gap = model opposite-form rate minus partner translators' rate on the same items, in percentage points,",
      "# with the paired 95% percentile interval from 2,000 talk-clustered bootstrap resamples (scripts/03_score.py).",
      "# Source: results/main/scores.json (armA, ctx talk); written by scripts/06_make_numbers.py (proportions x 100, 2 decimals).",
      "direction,language,model,gap,lo,hi"]
for g, dname in (("E", "E"), ("I", "I")):
    for code, name in LANGS:
        for m in MODELS_:
            r = next(x for x in scores["armA"] if x["model"] == m and x["lang"] == code and x["ctx"] == "talk" and x["gold"] == g)
            h1.append(f"{dname},{name},{MODEL[m]},{100 * r['gap']:.2f},{100 * r['gap_ci'][0]:.2f},{100 * r['gap_ci'][1]:.2f}")
(FD / "h1_gaps.csv").write_text("\n".join(h1) + "\n")
for g in ("E", "I"):  # one file per panel (direction)
    (FD / f"h1_gaps_{g}.csv").write_text("\n".join(h1[:4] + [l for l in h1[4:] if l.startswith(g + ",")]) + "\n")
RUN = {"main-sonnet-high": "Sonnet 5.5, high (first)", "sonnet-high-repeat": "Sonnet 5.5, high (repeat)",
       "opus-low": "Opus 5.5, low", "main-opus-medium": "Opus 5.5, medium (first)", "sonnet-max": "Sonnet 5.5, max"}
rr = ["# Arm B (50 pairs x 2 cues x Telugu, Tamil; 200 requests per run): opposite-form rate (% of one-form outputs) with a 95% percentile",
      "# interval from 2,000 bootstrap resamples of the 50 pairs (scripts/x_reasoning_score.py). Blank lo/hi: 0 of 194, where the resampled interval is degenerate.",
      "# Source: results/reasoning/results.json; written by scripts/06_make_numbers.py (proportions x 100, 2 decimals).",
      "run,model,rate,lo,hi"]
th = ["# Same runs: share of billed calls that reported thinking tokens (%). Source: results/reasoning/results.json.",
      "run,model,thinking"]
for key, lab in RUN.items():
    c = xr["conditions"][key]
    lo, hi = c["pooled"]["ci_pairs"]
    model = "Sonnet 5.5" if "sonnet" in key else "Opus 5.5"
    lohi = ("", "") if c["pooled"]["opposite"] == 0 else (f"{100 * lo:.2f}", f"{100 * hi:.2f}")
    rr.append(f"\"{lab}\",{model},{100 * c['pooled']['rate']:.2f},{lohi[0]},{lohi[1]}")
    th.append(f"\"{lab}\",{model},{100 * c['calls_with_thinking'] / c['calls_billed']:.1f}")
(FD / "reasoning_rate.csv").write_text("\n".join(rr) + "\n")
(FD / "reasoning_thinking.csv").write_text("\n".join(th) + "\n")

# H4 per language, one file per direction (figure F1)
for g in ("E", "I"):
    out_ = ["# Arm A: change in the opposite-form rate from sentence-only to full-talk context (talk - sentence), percentage points, same items,",
            "# with the paired 95% percentile interval from 2,000 talk-clustered bootstrap resamples (scripts/07_secondary.py, H4).",
            "# Source: results/main/secondary.json; written by scripts/06_make_numbers.py (proportions x 100, sign flipped to talk - sentence, 2 decimals).",
            "language,model,change,lo,hi"]
    for code, name in LANGS:
        for m in MODELS_:
            f = next(r for r in sec["H4"] if r["model"] == m and r["lang"] == code and r["gold"] == g and r["contrast"] == "sentence - talk")
            out_.append(f"{name},{MODEL[m]},{nz(-100 * f['diff'])},{nz(-100 * f['ci'][1])},{nz(-100 * f['ci'][0])}")
    (FD / f"h4_change_{g}.csv").write_text("\n".join(out_) + "\n")

# Figure: outcome composition at full-talk context, all languages pooled (models) and partner translations on the same items
comp = ["# Arm A, full-talk context, all six languages pooled: share of outputs (%) with each outcome against the gold.",
        "# Models: every main-stage Arm A output at full-talk context; partners: every partner translation of the same items.",
        "# Source: results/main/scores.json (armA, ctx talk, outcome counts); written by scripts/06_make_numbers.py (counts / total x 100, 1 decimal).",
        "outcome,who,percent"]
tot = {}
for m in MODELS_:
    c = Counter()
    for r in scores["armA"]:
        if r["model"] == m and r["ctx"] == "talk":
            for k in ("same", "opposite", "both", "neither"):
                c[k] += r["system"][k]
    tot[MODEL[m]] = c
c = Counter()
for r in scores["armA"]:
    if r["model"] == "claude-sonnet-5-5" and r["ctx"] == "talk":
        for k in ("same", "opposite", "both", "neither"):
            c[k] += r["partners"][k]
tot["Partner translators"] = c
for k in ("same", "opposite", "both", "neither"):
    for who, cc in tot.items():
        comp.append(f"{k},{who},{100 * cc[k] / sum(cc.values()):.1f}")
(FD / "outcomes.csv").write_text("\n".join(comp) + "\n")
for who, cc in tot.items():
    put("nOut" + {"Sonnet 5.5": "Son", "Opus 5.5": "Opu", "Partner translators": "Hum"}[who], num(sum(cc.values())), f"outputs in the outcome figure, {who}", SRC_S)

# Figure: contradictions per pair, Sonnet 5.5 at high effort (main run and repeat)
pp_ = ["# Arm B, Sonnet 5.5 at high effort: number of the 50 pairs by how many of their 4 translations (2 cues x Telugu, Tamil)",
       "# used the form opposite to the cue (outputs with both or neither forms count as not opposite).",
       "# Source: main-stage and reasoning-test outputs, labelled with patterns p4; written by scripts/06_make_numbers.py (counts).",
       "errors,run,pairs"]
for key, lab_ in (("main-sonnet-high", "Main run"), ("sonnet-high-repeat", "Repeat")):
    stage, sf = SET[key]
    st = json.loads((ROOT / sf).read_text())
    per = Counter()
    for r in rows(output_folder(STUDY, stage, st) / "outputs.jsonl"):
        if r["id"].startswith("B-"):
            q = pairs[r["id"].split("|")[0]]
            lab = classify(r["id"].split("|")[1], r["answer"]["translation"])
            per[q["pair"]] += int(lab in ("E", "I") and lab != q["gold"])
    dist = Counter(per[f"P{i:02d}"] for i in range(1, 51))
    for e in range(5):
        pp_.append(f"{e},{lab_},{dist[e]}")
    if key == "main-sonnet-high":
        put("pairsAnyErr", str(sum(v for k, v in dist.items() if k > 0)), "pairs with at least one contradiction, Sonnet main run", "outputs")
        put("pairsMaxErr", str(max(k for k, v in dist.items() if v)), "most contradictions in one pair (of 4), Sonnet main run", "outputs")
(FD / "pair_errors.csv").write_text("\n".join(pp_) + "\n")

# Keep both run-level outcomes and the original collapsed grid.
opp_cells = {}
for key in ("main-sonnet-high", "sonnet-high-repeat"):
    stage, sf = SET[key]
    st = json.loads((ROOT / sf).read_text())
    cells = {}
    for r in rows(output_folder(STUDY, stage, st) / "outputs.jsonl"):
        if r["id"].startswith("B-"):
            item, lang = r["id"].split("|")[:2]
            q = pairs[item]
            lab = classify(lang, r["answer"]["translation"])
            cells[(lang, q["gold"], q["pair"])] = ("match" if lab == q["gold"] else
                                                  "opposite" if lab in ("E", "I") else lab)
    assert len(cells) == 200, (key, len(cells))
    opp_cells[key] = cells
grid = ["# Arm B, Sonnet 5.5 at high effort: each translation (pair x cue x language) by the runs in which it used the form",
        "# opposite to the cue: main run, repeat (the same 200 requests), both or neither (both/neither outputs count as not opposite).",
        "# Source: main-stage and reasoning-test outputs, labelled with patterns p4; written by scripts/06_make_numbers.py (no computation beyond labels).",
        "translation,pair,state"]
ROWNAME = {("te", "I"): "Telugu, inclusive cue", ("te", "E"): "Telugu, exclusive cue",
           ("ta", "I"): "Tamil, inclusive cue", ("ta", "E"): "Tamil, exclusive cue"}
paired = ["language,cue,pair,main,repeat"]
for (lang, gold), rname in ROWNAME.items():
    for i in range(1, 51):
        cell = (lang, gold, f"P{i:02d}")
        main, repeat = opp_cells["main-sonnet-high"][cell], opp_cells["sonnet-high-repeat"][cell]
        paired.append(f"{lang},{gold},P{i:02d},{main},{repeat}")
        m, rp = main == "opposite", repeat == "opposite"
        state = "both runs" if m and rp else "main run only" if m else "repeat only" if rp else "neither run"
        grid.append(f'"{rname}",P{i:02d},{state}')
(FD / "pair_grid.csv").write_text("\n".join(grid) + "\n")
(FD / "pair_runs.csv").write_text("\n".join(paired) + "\n")

# Figure (redrawn per the figure audit, F1): commitment by target language, models vs human translators into the same language
items_a = {r["id"]: r for r in rows(ROOT / "items/draft/armA-pilot.jsonl")}
for code, name in (("id", "Indonesian"), ("vi", "Vietnamese")):
    lines_ = [f"# Translations into {name}, full-talk context for the models: share (%) with exactly one clusivity form, both forms, or neither.",
              f"# Models: main-stage outputs for the {name} items (scores.json armA, ctx talk). Human translators: TED translations into {name}",
              "# that serve as partner translations for items in the other languages (items/draft/armA-pilot.jsonl). Written by scripts/06_make_numbers.py (counts / total x 100, 1 decimal).",
              "outcome,who,percent"]
    groups = {}
    for m in MODELS_:
        c = Counter()
        for r in scores["armA"]:
            if r["model"] == m and r["ctx"] == "talk" and r["lang"] == code:
                for k in ("same", "opposite", "both", "neither"):
                    c[k] += r["system"][k]
        groups[MODEL[m]] = {"one": c["same"] + c["opposite"], "both": c["both"], "neither": c["neither"]}
    c = Counter(it["partners"][code] for it in items_a.values() if code in it["partners"])
    groups["Human translators"] = {"one": c["E"] + c["I"], "both": c["both"], "neither": c["neither"]}
    for k in ("one", "both", "neither"):
        for who, g in groups.items():
            lines_.append(f"{k},{who},{100 * g[k] / sum(g.values()):.1f}")
    (FD / f"commit_{code}.csv").write_text("\n".join(lines_) + "\n")
    for who, g in groups.items():
        tag = {"Sonnet 5.5": "Son", "Opus 5.5": "Opu", "Human translators": "Hum"}[who]
        put(f"neither{tag}{cap(code)}", pct(g["neither"] / sum(g.values())), f"share with neither form, translations into {name}, {who} (%)", "scores.json / armA-pilot.jsonl")
        put(f"nCommit{tag}{cap(code)}", num(sum(g.values())), f"translations into {name} in the commitment figure, {who}", "scores.json / armA-pilot.jsonl")
# ---------- write ----------
# ---------- post hoc sensitivity analyses (scripts/08_sensitivity.py, Dec 12; primary results unchanged) ----------
SEN = load_json(ROOT / "results/sensitivity/summary.json")
SRC_S = "results/sensitivity/summary.json (scripts/08_sensitivity.py, post hoc)"
V = SEN["variants"]
base = V["primary-replay"]["headline"]
key_of = lambda h: (h["verdict"], json.dumps(h["arm_a_counts"], sort_keys=True), h["h2_primary"])
put("sensDecisionsChanged", str(sum(key_of(V[v]["headline"]) != key_of(base) for v in ("p5", "lastdraft", "p5+lastdraft"))),
    "sensitivity variants (of 3) whose verdict, H1 language classes or H2 status differ from the primary", SRC_S)
nfc = SEN["nfc_scan"]["vi"]
put("sensViNfc", f"{nfc['not_nfc']:,}", "Vietnamese TED we-sentences not in Unicode NFC", SRC_S)
put("sensViNfcMissed", f"{sum(v for k, v in nfc['p4_label_changes_under_nfc'].items() if k.startswith('neither->') and k != 'neither->both'):,}",
    "of those, labelled neither by p4 but E or I after NFC normalization", SRC_S)
put("sensLastDraftN", str(sum(V["lastdraft"]["stats"]["lastdraft_flagged"].values())),
    "main-stage replies that correct themselves (scored on the last draft in the sensitivity analysis)", SRC_S)
p5c = V["p5"]["stats"]["commitment_by_target"]
for code, C in (("id", "Id"), ("vi", "Vi")):
    for who, tag in (("claude-sonnet-5-5", "Son"), ("claude-opus-5-5", "Opu"), ("human", "Hum")):
        put(f"sensNeither{tag}{C}", f"{p5c[code][who]['neither']:.1f}", f"p5: share (%) of translations into {code} using neither form ({who})", SRC_S)
vsplit = SEN["vi_human_neither_split"]
put("sensGoldDropped", str(sum(V["p5"]["stats"]["gold_changed"].values())), "p5: items dropped because the gold is no longer the same single form", SRC_S)
put("sensNeitherHumViNfc", f"{vsplit['nfc_only']['percent']:.1f}", "human translations into vi using neither form: p4 plus NFC only (%)", SRC_S)
put("sensNeitherHumViNoTa", f"{vsplit['p5_without_bare_ta']['percent']:.1f}", "human translations into vi using neither form: p5 without bare ta (%)", SRC_S)
put("sensMaxGap", f"{100 * V['p5']['headline']['max_full_talk_gap']:.1f}", "p5: largest full-talk model-minus-partner gap (points)", SRC_S)
put("sensMaxUpper", f"{100 * V['p5']['headline']['max_full_talk_gap_upper']:.1f}", "p5: highest upper end of a full-talk gap interval (points)", SRC_S)
both_ = V["p5+lastdraft"]
put("sensThinkNoRate", pct(both_["stats"]["thinking_split"]["thinking_no"]["opposite"] / both_["stats"]["thinking_split"]["thinking_no"]["one_form"]), "p5 + last draft: Arm B opposite-form rate without thinking, five runs (%)", SRC_S)
put("sensThinkYesRate", pct(both_["stats"]["thinking_split"]["thinking_yes"]["opposite"] / both_["stats"]["thinking_split"]["thinking_yes"]["one_form"]), "p5 + last draft: Arm B opposite-form rate with thinking, five runs (%)", SRC_S)
VNAME = {"primary-replay": "Original", "p5": "Expanded", "lastdraft": "Final draft", "p5+lastdraft": "Both changes"}
rowsS = []
for v in ("primary-replay", "p5", "lastdraft", "p5+lastdraft"):
    h, st = V[v]["headline"], V[v]["stats"]
    sb = h["armB_all_rate"]["claude-sonnet-5-5"]
    ts = st["thinking_split"]
    rowsS.append(f"{VNAME[v]} & {h['arm_a_counts']['below5']} of 6 & {'reached' if h['h2_primary'] == 'reached' else h['h2_primary']} & "
                 f"{100 * h['max_full_talk_gap']:.1f} [{100 * h['max_full_talk_gap_upper']:.1f}] & {pct(sb[0] / sb[1])} ({sb[0]}/{sb[1]}) & "
                 f"{st['commitment_by_target']['vi']['human']['neither']:.1f} & "
                 f"{pct(ts['thinking_no']['opposite'] / ts['thinking_no']['one_form'])} / {pct(ts['thinking_yes']['opposite'] / ts['thinking_yes']['one_form'])} \\\\")
extra["sensitivity"] = rowsS

# ---------- Stage 2 (PREREG.md Stage 2, design C; scripts/09_stage2_score.py, frozen before Stage 2 data) ----------
S2 = load_json(ROOT / "results/stage2/scores.json")
SRC2 = "results/stage2/scores.json (scripts/09_stage2_score.py)"
S2TAG = {"gpt": "Gpt", "gemini": "Gem", "deepseek": "Dsk"}
S2NAME = {"gpt": "GPT-6.2 Sol", "gemini": "Gemini 4 Hydrogen", "deepseek": "DeepSeek V4.1 Flash"}


def ci_txt(ci):
    return f"[{pct(ci[0])}, {pct(ci[1])}]"


for short, tag in S2TAG.items():
    M2 = S2["models"][short]
    r2, nl = M2["R2_primary"], M2["R2_new_languages"]
    put(f"sTwo{tag}Rate", pct(r2["rate"]), f"Stage 2 R2: {short}, te+ta, P11-P50, default: opposite-form rate (%)", SRC2)
    put(f"sTwo{tag}CI", ci_txt(r2["ci"]), f"Stage 2 R2: {short}: 95% Clopper-Pearson interval (%)", SRC2)
    put(f"sTwo{tag}Opp", str(r2["opposite"]), f"Stage 2 R2: {short}: opposite-form translations", SRC2)
    put(f"sTwo{tag}N", str(r2["one_form"]), f"Stage 2 R2: {short}: one-form translations", SRC2)
    put(f"sTwo{tag}IdViRate", pct(nl["rate"]), f"Stage 2: {short}, id+vi, P11-P50, default: opposite-form rate (%)", SRC2)
    r4 = M2["R4"]
    put(f"sTwo{tag}PairsPos", str(r4["pairs_pos"]), f"Stage 2 R4: {short}: pairs with more contradictions in the lower-reasoning condition", SRC2)
    put(f"sTwo{tag}PairsNeg", str(r4["pairs_neg"]), f"Stage 2 R4: {short}: pairs with fewer contradictions in the lower-reasoning condition", SRC2)
    man = M2["manipulation"]["b-on"]
    put(f"sTwo{tag}OnShare", pct(man["share"]), f"Stage 2: {short}: share of high-effort calls with reasoning tokens (%)", SRC2)
    for cond, ctag in (("default", "Def"), ("b-off", "Off"), ("b-low", "Low"), ("b-on", "On")):
        if cond in M2["rates_by_condition"]:
            rc = M2["rates_by_condition"][cond]
            put(f"sTwo{tag}{ctag}Rate", pct(rc["rate"]), f"Stage 2: {short}, {cond}, all pairs, four languages: opposite-form rate (%)", SRC2)
dsk = S2["models"]["deepseek"]
passing = sorted(S2["models"][k]["R4"]["p_exact"] for k, v in S2["models"].items() if v["manipulation_passes"])
p_holm = min(1.0, len(passing) * dsk["R4"]["p_exact"])
assert dsk["R4"]["p_exact"] == passing[0] and dsk["R4"]["status"] == "holds"
put("sTwoDskP", f"<10^{{{math.ceil(math.log10(p_holm))}}}", "Stage 2 R4: DeepSeek, Holm-adjusted exact sign-test p (bound)", SRC2)
put("sTwoDskInclOpp", str(sum(c["opposite"] for c in dsk["R2_cells"] if c["lang"] in ("te", "ta") and c["cue"] == "I")),
    "Stage 2: DeepSeek te+ta P11-P50 default contradictions after an inclusive cue", SRC2)
put("sTwoGemNonzero", str(S2["models"]["gemini"]["R4"]["nonzero"]), "Stage 2 R4: Gemini, pairs that differ between low and high effort", SRC2)
put("sTwoHolds", str(sum(v["R2_primary"]["holds"] for v in S2["models"].values())), "Stage 2: models (of 3) for which R2 holds", SRC2)
# Figure (slope chart, 13 Dec): opposite-form rate with less reasoning and at high effort, all pairs, four languages,
# with the 95% Clopper-Pearson intervals 09_stage2_score.py wrote (rates_by_condition). Less reasoning: b-off for DeepSeek,
# b-low for GPT and Gemini (their reasoning cannot be turned off).
sl = ["# Stage 2, all 50 pairs x 2 cues x Telugu, Tamil, Indonesian, Vietnamese: opposite-form rate (% of one-form outputs) with less",
      "# reasoning (DeepSeek: reasoning off; GPT, Gemini: low effort) and at high effort, with 95% Clopper-Pearson intervals (%).",
      f"# Source: {SRC2}, models.*.rates_by_condition; written by scripts/06_make_numbers.py (x 100, 1 decimal).",
      "model,setting,rate,lo,hi"]
for short in ("deepseek", "gpt", "gemini"):
    rbc = S2["models"][short]["rates_by_condition"]
    low = "b-off" if "b-off" in rbc else "b-low"
    for cond, label in ((low, "Less reasoning"), ("b-on", "High effort")):
        rc = rbc[cond]
        sl.append(f"{S2NAME[short]},{label},{pct(rc['rate'])},{pct(rc['ci'][0])},{pct(rc['ci'][1])}")
(FD / "stage2_reasoning.csv").write_text("\n".join(sl) + "\n")
n_context_pairs = len({item["pair"] for item in pairs.values()})
sign_rows = ["model,setting,more_low,tied,more_high,status"]
for short in ("deepseek", "gpt", "gemini"):
    model = S2["models"][short]
    signs = model["R4"]
    low, high = signs["pairs_pos"], signs["pairs_neg"]
    setting = "Off" if "b-off" in model["rates_by_condition"] else "Low"
    sign_rows.append(f"{S2NAME[short]},{setting},{low},{n_context_pairs - low - high},{high},{signs['status']}")
(FD / "stage2_signs.csv").write_text("\n".join(sign_rows) + "\n")
for short, tag in S2TAG.items():
    rbc = S2["models"][short]["rates_by_condition"]
    put(f"sTwo{tag}NLow", str(rbc["b-off" if "b-off" in rbc else "b-low"]["one_form"]), f"Stage 2: {short}, less-reasoning condition: one-form outputs, all pairs, four languages", SRC2)
    put(f"sTwo{tag}NOn", str(rbc["b-on"]["one_form"]), f"Stage 2: {short}, high effort: one-form outputs, all pairs, four languages", SRC2)
CL = S2["claude_new_languages"]
for m, tag in (("claude-sonnet-5-5", "Son"), ("claude-opus-5-5", "Opu")):
    put(f"sTwo{tag}IdViRate", pct(CL[m]["R2_new_languages"]["rate"]), f"Stage 2: {m}, id+vi, P11-P50: opposite-form rate (%)", SRC2)
# Stage 1 Claude, te+ta pooled on P11-P50 (results/main/scores.json armB), for the Stage 2 table
S1B = load_json(ROOT / "results/main/scores.json")["armB"]
s1 = {m: [sum(r["opposite"] for r in S1B if r["model"] == m and r["set"].startswith("primary")),
          sum(r["one_form"] for r in S1B if r["model"] == m and r["set"].startswith("primary"))] for m in MODEL}
put("sTwoSonTeTaRate", pct(s1["claude-sonnet-5-5"][0] / s1["claude-sonnet-5-5"][1]), "Stage 1: Sonnet 5.5, te+ta pooled, P11-P50: opposite-form rate (%)", "results/main/scores.json")
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("stage2_score", ROOT / "scripts/09_stage2_score.py")
_s2mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_s2mod)
# Telugu review of the Stage 2 flags (native-speaker author, blind to model; items/native-checks-stage2.json)
SHEET = (ROOT / "items/checks/te-stage2-contradictions.filled.md").read_text(encoding="utf-8")
KEY = json.loads((ROOT / "items/checks/te-stage2-contradictions.key.json").read_text())["rows"]
partA, partB = SHEET.split("## Part B")
put("revTwoN", str(sum(1 for k in KEY if k["row"].startswith("A"))), "Stage 2 Telugu rows flagged opposite and reviewed", "items/checks/te-stage2-contradictions.key.json")
put("revTwoYes", str(partA.count("| yes |")), "of those, confirmed opposite form", "items/checks/te-stage2-contradictions.filled.md")
put("revTwoNeiN", str(sum(1 for k in KEY if k["row"].startswith("B"))), "Stage 2 Telugu rows labelled neither and reviewed", "items/checks/te-stage2-contradictions.key.json")
verdicts_b = [l.rstrip(" |").rsplit("|", 1)[-1].strip() for l in partB.split("\n") if l.startswith("| ") and l[2].isdigit()]
put("revTwoEmph", str(sum(v.startswith(("మేమే", "మనమే")) for v in verdicts_b)), "of those, with an emphatic form p4 misses (మేమే/మనమే)", "items/checks/te-stage2-contradictions.filled.md")
rows2 = []
for m, name in (("claude-sonnet-5-5", "Sonnet 5.5"), ("claude-opus-5-5", "Opus 5.5")):
    o, n = s1[m]
    nl = CL[m]["R2_new_languages"]
    rows2.append(f"{name}$^\\ast$ & {pct(o / n)} ({o}/{n}) & {pct(nl['rate'])} ({nl['opposite']}/{nl['one_form']}) & -- \\\\")
R4TXT = {"holds": "supported", "not tested: manipulation check failed": "untested",
         "uninformative: fewer than 8 non-zero pairs": "too few"}
for short in ("gpt", "gemini", "deepseek"):
    M2 = S2["models"][short]
    r2, nl, r4 = M2["R2_primary"], M2["R2_new_languages"], M2["R4"]
    rows2.append(f"{S2NAME[short]} & {pct(r2['rate'])} ({r2['opposite']}/{r2['one_form']}) & {pct(nl['rate'])} ({nl['opposite']}/{nl['one_form']}) & "
                 f"{R4TXT[r4['status']]} \\\\")
extra["stagetwo"] = rows2

# Post hoc checks only. Reuse the original pair bootstrap and Stage 2 sign test.
def pair_labels(records):
    lab = _s2mod.labelled(records, classify)
    expected = {(f"P{j:02}", q, lang) for j in range(1, 51) for q in "IE" for lang in ("te", "ta")}
    selected = {k: v for k, v in lab.items() if v[2] in ("te", "ta")}
    assert len(records) == len(lab) and len(selected) == len(expected)
    assert {v[:3] for v in selected.values()} == expected
    return selected


claude_lab = {k: pair_labels(records) for k, records in claude_b.items()}
defaults = {MODEL["claude-sonnet-5-5"]: claude_lab["main-sonnet-high"],
            MODEL["claude-opus-5-5"]: claude_lab["main-opus-medium"]}
for short, name in S2NAME.items():
    defaults[name] = pair_labels(_s2mod.load("main", short, "default"))
# Derive post hoc outcomes from saved scores without releasing any text.
SRC_R = "results/reviews/summary.json"
SRC_AI = "results/reviews/astra-2026-12-18.json"
RV, AI = load_json(ROOT / SRC_R), load_json(ROOT / SRC_AI)
primary_ids = sorted({r["pair"] for r in pairs.values() if int(r["pair"][1:]) >= _s2mod.PRIMARY_FROM})
primary = {m: {(p, q, l): y for p, q, l, y in lab.values() if p in primary_ids}
           for m, lab in defaults.items()}
# IDs transcribed from the original wording notes, also in manuscript/passage-guide.md.
noted = {"P19", "P21", "P26", "P30", "P35", "P42", "P43"}  # P26, P42 added Dec 22 (final check)
data = dict(models=list(defaults), items={})
for p in primary_ids:
    inc = pairs[f"B-{p}-I"]
    explicit = inc["cue"].startswith("You and I")
    assert explicit == (inc["cue_type"] == "pair")
    data["items"][p] = dict(
        you_and_i=explicit, exclusion=pairs[f"B-{p}-E"]["cue_type"],
        original_unclear=p in RV["english"]["dropped"], astra_unclear=p in AI["english"]["dropped"],
        wording_note=p in noted,
        labels={m: {l: [obs[p, q, l] for q in "IE"] for l in ("te", "ta")} for m, obs in primary.items()})
paired = analyze(data)
(MS / "analysis").mkdir(exist_ok=True)
(MS / "analysis/outcomes.json").write_text(encode(data))
(MS / "analysis/paired-results.json").write_text(encode(paired))
SRC_PAIR = "scripts/paired_contexts.py (default outputs and workbook exclusions)"
tot = paired["totals"]
direction = paired["directions"]
comparable = sum(tot[k] for k in ("switch", "inclusive", "exclusive", "reversal"))
reversals = tot["reversal"]
unchanged_count = tot["exclusive"] + tot["inclusive"]
assert comparable + tot["ineligible"] == len(defaults)*2*len(primary_ids)
for tag, label in (("Correct","switch"), ("Inclusive","inclusive"), ("Exclusive","exclusive"),
                   ("Explicit","explicit_items"), ("Other","other_items"), ("None","no_failure_items")):
    put("paired"+tag, str(tot[label]), "Test set: "+label, SRC_PAIR)
for tag, key in (("Affected","items"), ("Single","singleton"), ("Repeated","repeated"),
                 ("Models","multiple_models"), ("Languages","both_languages"),
                 ("Joint","both_criteria"), ("Matched","multiple_bilingual_models"),
                 ("Within","same_model_both")):
    put("items"+tag, str(direction["any"][key]), "Distinct items with comparable failures: "+key, SRC_PAIR)
for tag, key in (("Items","items"), ("Flagged","unclear_items"), ("FlaggedErrors","unclear_errors"),
                 ("Astra","astra_items"), ("AstraErrors","astra_errors")):
    put("retainedIncl"+tag, str(direction["inclusive"][key]), "Kept inclusive: "+key, SRC_PAIR)
put("retainedExclItems", str(direction["exclusive"]["items"]), "Items with exclusive retention", SRC_PAIR)
put("zeroUpper", pct(paired["zero_pair_upper"]), "One-sided 95% binomial upper bound for zero of 40 pairs", SRC_PAIR)
extra["directionitems"] = []
for state, label in (("exclusive","Exclusive"), ("inclusive","Inclusive"), ("any","Total")):
    cells = [str(direction[state][k]) for k in ("items","singleton","repeated","multiple_models",
              "both_languages","both_criteria","same_model_both","multiple_bilingual_models")]
    extra["directionitems"].append(label + " & " + " & ".join(cells) + r" \\")
baseline = paired["permutations"]["eligibility"]
for name, value in [("Expected",f'{baseline["expected"]:.2f}'), ("Low",baseline["low"]),
                    ("High",baseline["high"]), ("Tail",f'{baseline["lower_tail"]:.4f}'),
                    ("Vary",baseline["varying_items"])]:
    put("perm"+name, str(value), "Exact eligibility-stratified permutation: "+name, SRC_PAIR)
put("permStrictVary", str(paired["permutations"]["both_types"]["varying_items"]),
    "Items in variable groups after both context restrictions", SRC_PAIR)
sub = paired["excluding_unclear"]
# The paper states one count for both subsets; fail if they ever differ.
assert len({(s["repeated"], s["repeated_one_way"]) for s in sub.values()}) == 1
assert all(s["repeated"] == s["repeated_one_way"] for s in sub.values())
put("itemsRepeatedSub", str(sub["original"]["repeated"]),
    "Items with repeated errors, all one direction, after either workbook's unclear items are dropped", SRC_PAIR)
for key, tag in (("original","Orig"), ("astra","Astra")):
    stat = sub[key]["permutations"]["eligibility"]
    for name, value in [("Items", sub[key]["pairs"]), ("Expected", f'{stat["expected"]:.2f}'),
                        ("Low", stat["low"]), ("High", stat["high"]), ("Tail", f'{stat["lower_tail"]:.2g}')]:
        put("perm"+tag+name, str(value), f"Eligibility permutation without {key}-unclear items: "+name, SRC_PAIR)
extra["permutations"] = []
blocks = [(len(paired["items"]), paired["permutations"]),
          (sub["original"]["pairs"], sub["original"]["permutations"]),
          (sub["astra"]["pairs"], sub["astra"]["permutations"])]
for b, (npairs, perms) in enumerate(blocks):
    if b:
        extra["permutations"].append(r"\midrule")
    for scheme,label in (("eligibility","Eligibility"), ("opening","Also match “You and I”"),
                         ("both_types","Also match exclusion type")):
        stat = perms[scheme]
        sizes = ", ".join(map(str,stat["group_sizes"]))
        first = str(npairs) if scheme == "eligibility" else ""
        extra["permutations"].append(f'{first} & {label} & {sizes} & {stat["expected"]:.2f} & {stat["low"]}--{stat["high"]} & {stat["lower_tail"]:.5f}'+r" \\")

extra["pairchecks"], extra["construction"] = [], []
for name, obs in primary.items():
    affected = {p for (p, q, lg), y in obs.items() if y == "opposite"}
    by = paired["by_model"][name]
    counts = []
    for langs in (("te",), ("ta",), ("te","ta")):
        c = Counter(y for (p, q, lg), y in obs.items() if lg in langs)
        x, n = c["opposite"], c["same"] + c["opposite"]
        counts.append(f"{x}/{n}")
    lo, hi = pair_ci(obs)
    interval = f"[{pct(lo)}, {pct(hi)}]" if x else "--"
    outcomes = [str(by["all"][k]) for k in ("eligible","switch","exclusive","inclusive","reversal")]
    cells = [name, f"{len(affected)}/{len(primary_ids)}", *outcomes, *counts, pct(x/n), interval]
    extra["pairchecks"].append(" & ".join(cells)+r" \\")
    cells = [name]
    for key in ("explicit","other"):
        a = by[key]
        cells.extend([f'{a["switch"]}/{a["eligible"]}', pct(a["switch"]/a["eligible"])])
    for key in ("te","ta"):
        cells.extend([str(by[key]["exclusive"]), str(by[key]["inclusive"])])
    extra["construction"].append(" & ".join(cells)+r" \\")

# Figure 3 uses the same whole-pair percentile intervals for both panels.
# Preserve the original primary exact intervals in the appendix.
fm = ["# Default test translations. Rates and whole-English-pair 95% bootstrap intervals (%).",
      "# Blank interval means all resampled rates are zero. Source: labelled stage 1 and 2 outputs.",
      "model,languages,rate,lo,hi"]
exact_ci, exact_ci_idvi = {}, {}
for short, name in {**MODEL, **S2NAME}.items():
    if short in MODEL:
        config = load_json(ROOT / f"resources/settings/stage2/{short}-idvi.json")
        other_rows = rows(output_folder(STUDY, "main", config) / "outputs.jsonl")
    else:
        other_rows = _s2mod.load("main", short, "default")
    other = {(p,q,l): y for p,q,l,y in _s2mod.labelled(other_rows, classify).values()
             if p in primary_ids and l in ("id","vi")}
    for label, obs in (("Telugu and Tamil",primary[name]), ("Indonesian and Vietnamese",other)):
        assert len(obs) == 4*len(primary_ids)
        c = Counter(obs.values())
        x, n = c["opposite"], c["same"] + c["opposite"]
        if label == "Telugu and Tamil":
            interval = _s2mod.clopper_pearson(x,n)
            exact_ci[name] = f"[{pct(interval[0])}, {pct(interval[1])}]"
            if short in S2NAME:
                assert (interval[0] > _s2mod.THRESH) == S2["models"][short]["R2_primary"]["holds"]
        else:
            ref = (CL if short in MODEL else S2["models"])[short]["R2_new_languages"]
            assert (x,n) == (ref["opposite"],ref["one_form"])
            # PREREG S2.5 R2: the same pooled rule on Indonesian and Vietnamese, a secondary result.
            interval = _s2mod.clopper_pearson(x,n)
            assert (interval[0] > _s2mod.THRESH) == ref["holds"]
            exact_ci_idvi[name] = f"[{pct(interval[0])}, {pct(interval[1])}]"
            if short == "gpt":
                put("sTwoGptIdViLo", pct(interval[0]), "GPT, Indonesian+Vietnamese default P11-P50: Clopper-Pearson lower limit (%), secondary R2", "results/stage2/scores.json")
        lo,hi = pair_ci(obs)
        fm.append(",".join([name,label,pct(x/n),pct(lo) if x else "",pct(hi) if x else ""]))
(FD / "stage2_models.csv").write_text("\n".join(fm)+"\n")
for j, name in enumerate(defaults):
    fields = extra["stagetwo"][j].split(" & ")
    fields.insert(2,exact_ci[name])
    fields.insert(4,exact_ci_idvi[name])
    extra["stagetwo"][j] = " & ".join(fields)

put("primaryPossible", str(len(extra["pairchecks"]) * 40 * 2),
    "Possible pairs of translations at default settings across five models, 40 pairs and two languages", SRC_S)
put("primaryComparable", str(comparable), "P11–P50, default: model-language-pair combinations with one form after each cue", "Arm B main outputs, both stages")
put("primaryUnchanged", str(unchanged_count), "Of those combinations, the same reading after both cues", "Arm B main outputs, both stages")
put("primaryReversed", str(reversals), "Of those combinations, opposite to both cues", "Arm B main outputs, both stages")

# Check for a token-limit explanation of R4 using DeepSeek's same-cap default.
ds_runs = {cond: _s2mod.load("main", "deepseek", cond) for cond in ("b-off", "default", "b-on")}
for cond, records in ds_runs.items():
    limit = 16000 if cond == "b-on" else 8192
    assert len(records) == len({r["id"] for r in records}) == 400
    assert all(r["parameters"]["max_tokens"] == limit and r["finish_reason"] == "stop" for r in records)
assert all(r["usage"]["reasoning_tokens"] > 0 for r in ds_runs["default"])
put("dskPeakTokens", num(max(r["usage"]["completion_tokens"] for cond in ("b-off", "b-on") for r in ds_runs[cond])),
    "DeepSeek R4: maximum completion tokens over both conditions", "results/study-stage2/main")

extra["pairsigns"] = []
for label, first, second in [
    ("Sonnet high (repeat) vs. max", "sonnet-high-repeat", "sonnet-max"),
    ("Sonnet high (repeat) vs. high (first)", "sonnet-high-repeat", "main-sonnet-high"),
    ("Opus low vs. medium", "opus-low", "main-opus-medium"),
]:
    result = _s2mod.r4_pairs(claude_lab[first], claude_lab[second])
    pvalue = result["p_exact"]
    display = r"$<0.0001$" if pvalue < .0001 else f"{pvalue:.4f}"
    extra["pairsigns"].append(f"{label} & {result['pairs_pos']} & {result['pairs_neg']} & {display} \\\\")

# Original and Astra workbooks are separate post hoc checks (scripts/11_score_reviews.py).
assert AI["english"]["dropped"] == ["P17", "P36"]
assert RV["english"]["dropped"] == ["P12", "P17", "P36", "P48"]
assert AI["scoring"]["Tamil"]["Set 1"] == RV["scoring"]["Tamil"]["Set 1"]
assert AI["scoring"]["Indonesian"] == RV["scoring"]["Indonesian"]
assert not AI["flagged_opposites"].get("new") and not RV["flagged_opposites"].get("new")
put("astraEnValid", str(AI["english"]["validated"]), "Astra English subset, pairs retained", SRC_AI)
put("astraViAgree", str(AI["scoring"]["Vietnamese"]["Set 1"]["agree"]), "Vietnamese strings where Astra matched p4", SRC_AI)
put("astraViFlag", str(AI["flagged_opposites"]["vi"]["confirmed"]), "Vietnamese flagged outputs where Astra matched p4", SRC_AI)
en = RV["english"]
put("revEnPairs", str(en["pairs"]), "English review: primary pairs judged (original workbook, both cues)", SRC_R)
put("revEnValid", str(en["validated"]), "English review: pairs where both workbook labels matched the intended readings", SRC_R)
put("revEnDropped", str(en["pairs"] - en["validated"]), "English review: pairs dropped by the original retention rule", SRC_R)
put("revEnIncl", str(en["decisions"].get("I:includes", 0)), "English review: inclusive cues read as including the listener", SRC_R)
put("revEnExcl", str(en["decisions"].get("E:excludes", 0)), "English review: exclusive cues read as excluding the listener", SRC_R)
assert en["decisions"].get("I:includes", 0) + en["decisions"].get("I:excludes", 0) + en["decisions"].get("I:unclear", 0) == en["pairs"]
RR = RV["rates"]
put("revValSonRate", pct(RR["sonnet|te+ta"]["validated"]["rate"]), "Sonnet main run, Telugu+Tamil, validated pairs: opposite-form rate (%)", SRC_R)
for short, tag in (("gpt", "Gpt"), ("deepseek", "Dsk")):
    put(f"revVal{tag}Lo", pct(RR[f"{short}|te+ta"]["validated"]["cp_lo"]), f"{short}, Telugu+Tamil, validated pairs: Clopper-Pearson lower limit (%)", SRC_R)
    put(f"revRead{tag}Lo", pct(RR[f"{short}|te+ta"]["reader_labels"]["cp_lo"]), f"{short}, Telugu+Tamil, original workbook labels for Tamil: Clopper-Pearson lower limit (%)", SRC_R)
    put(f"revVal{tag}Rate", pct(RR[f"{short}|te+ta"]["validated"]["rate"]),
        f"{short}, Telugu+Tamil, test pairs retained by native English judgments, rate (%)", SRC_R)
FO = RV["flagged_opposites"]
assert RV["distinct_flagged_tamil_strings"] == AI["distinct_flagged_tamil_strings"]
put("revTaDistinctFlags", str(RV["distinct_flagged_tamil_strings"]),
    "Distinct Tamil workbook rows covering flagged default test outputs", SRC_R)
for code, tag in (("ta", "Ta"), ("id", "Id"), ("vi", "Vi")):
    put(f"rev{tag}Flag", str(FO[code].get("confirmed", 0)), f"{code}: default P11-P50 opposites flagged by p4 whose form matched the original workbook", SRC_R)
    put(f"rev{tag}FlagN", str(sum(FO[code].values())), f"{code}: default P11-P50 opposites flagged by p4", SRC_R)
put("revNewOpp", str(sum(FO.get("new", {}).values())), "opposites under original workbook labels that p4 did not flag (ta, id, vi)", SRC_R)
for lang, tag in (("Tamil", "Ta"), ("Indonesian", "Id"), ("Vietnamese", "Vi")):
    s1 = RV["scoring"][lang]["Set 1"]
    put(f"rev{tag}Agree", str(s1["agree"]), f"{lang} Set 1: distinct strings where the original workbook label equals p4", SRC_R)
    put(f"rev{tag}Set", str(s1["strings"]), f"{lang} Set 1: distinct default translations of P11-P50 judged", SRC_R)
    put(f"rev{tag}Missed", str(sum(v for k, v in s1["differ"].items() if k.startswith("p4 neither / reader") and k[-1] in "IE")),
        f"{lang} Set 1: strings p4 labelled neither where the original workbook gave one form", SRC_R)
extra["reviews"] = []
for short, name in (("sonnet", "Sonnet 5.5$^\\ast$"), ("opus", "Opus 5.5$^\\ast$"), ("gpt", "GPT-6.2 Sol"),
                    ("gemini", "Gemini 4 Hydrogen"), ("deepseek", "DeepSeek V4.1 Flash")):
    cells = []
    orig = RR[f"{short}|te+ta"]
    astra = AI["rates"][f"{short}|te+ta"]
    assert orig["all"] == astra["all"] and orig["reader_labels"] == astra["reader_labels"]
    for c in (orig["all"], orig["validated"], astra["validated"], orig["reader_labels"]):
        cells.append(f"{c['opposite']}/{c['one_form']} & {pct(c['rate'])} & {pct(c['cp_lo'])}")
    extra["reviews"].append(f"{name} & {' & '.join(cells)} \\\\")

# Stage 3: 20 pairs written by a person (PREREG-stage3-2026-12-21.md). scores.json from the frozen scorer
# (scripts/13_stage3_score.py); extra.json (per language, exploratory directions) from scripts/14_stage3_extra.py;
# native-checks.json (counts only), scored from the returned reader sheets.
SRC3, SRC3X, SRC3N = "results/stage3/scores.json", "results/stage3/extra.json", "results/stage3/native-checks.json"
S3R = load_json(ROOT / SRC3)
S3X = json.loads((ROOT / SRC3X).read_text())
S3N = json.loads((ROOT / SRC3N).read_text())
S3M = {"claude-sonnet-5-5": ("Son", "Sonnet 5.5"), "claude-opus-5-5": ("Opu", "Opus 5.5"),
       "openai/gpt-6.2-sol": ("Gpt", "GPT-6.2 Sol"), "google/gemini-4-hydrogen": ("Gem", "Gemini 4 Hydrogen"),
       "deepseek/deepseek-v4.1-flash": ("Dsk", "DeepSeek V4.1 Flash")}
assert set(S3R["models"]) == set(S3M) == set(S3X["by_lang"]) and S3R["pairs"] == S3X["pairs"]
put("hpPairs", str(S3R["pairs"]), "Stage 3: English pairs written by a person", SRC3)
for m, (tag, _) in S3M.items():
    r = S3R["models"][m]
    assert r["returned"] == r["expected"]
    assert sum(v["opposite"] for v in S3X["by_lang"][m].values()) == r["opposite"]
    assert sum(v["one_form"] for v in S3X["by_lang"][m].values()) == r["one_form"]
    put(f"hp{tag}Rate", pct(r["rate"]), f"Stage 3, {m}: contradictions among one-form translations, Telugu+Tamil (%)", SRC3)
hi_err = [S3R["models"][m]["rate"] for m in ("claude-sonnet-5-5", "openai/gpt-6.2-sol", "deepseek/deepseek-v4.1-flash")]
put("hpLow", pct(min(hi_err)), "Stage 3: lowest rate among Sonnet, GPT and DeepSeek (%)", SRC3)
put("hpHigh", pct(max(hi_err)), "Stage 3: highest rate among Sonnet, GPT and DeepSeek (%)", SRC3)
assert S3R["models"]["claude-opus-5-5"]["opposite"] == 0 and S3R["models"]["google/gemini-4-hydrogen"]["opposite"] == 1
put("hpZeroUpper", pct(S3R["models"]["claude-opus-5-5"]["zero_error_upper"]),
    "Stage 3, Opus: one-sided 95% upper bound per pair for zero of 20 pairs", SRC3)
T3 = S3X["sentences"]["totals"]
paired_sum = Counter()
for m in S3M:
    for lg in S3R["models"][m]["paired"].values():
        paired_sum.update({k: v for k, v in lg.items() if k != "not_comparable"})
assert all(paired_sum.get(k, 0) == v for k, v in T3.items()) and T3["both_wrong"] == 0
put("hpComparable", str(sum(T3.values())), "Stage 3: model-language-pair combinations with one form in both contexts", SRC3X)
put("hpCorrect", str(T3["switch"]), "Stage 3: of those, correct switch", SRC3X)
put("hpKeptExcl", str(T3["kept_exclusive"]), "Stage 3: of those, exclusive reading in both contexts", SRC3X)
put("hpKeptIncl", str(T3["kept_inclusive"]), "Stage 3: of those, inclusive reading in both contexts", SRC3X)
SX = S3X["sentences"]
assert SX["repeated"] - SX["repeated_one_way"] == len(SX["mixed"]) == 5
put("hpRepeated", str(SX["repeated"]), "Stage 3 (exploratory): sentences with more than one comparable error", SRC3X)
put("hpRepeatedOneWay", str(SX["repeated_one_way"]), "Stage 3 (exploratory): of those, all errors in one direction", SRC3X)
for lg, tag in (("te", "Te"), ("ta", "Ta")):
    flags = sum(S3X["by_lang"][m][lg]["opposite"] for m in S3M)
    assert S3N[lg]["outputs"] == S3N[lg]["agree"] == flags and S3N[lg]["text_mismatches"] == 0
    put(f"hpFlag{tag}", str(flags), f"Stage 3: flagged {lg} outputs, all confirmed by the native reader", SRC3N)
    put(f"hpRows{tag}", str(S3N[lg]["rows"]), f"Stage 3: rows in the {lg} check sheet (identical translations merged)", SRC3N)
# Post hoc (Dec 22): native check of unflagged Opus/Gemini outputs (PREREG-unflagged-check-2026-12-22.md,
# scripts/16_unflagged_check.py score -> results/unflagged-check/{te,ta}.json).
UF = {lg: json.loads((ROOT / f"results/unflagged-check/{lg}.json").read_text()) for lg in ("te", "ta")}
uf_rows = [o for lg in UF.values() for o in lg["outputs"]]
assert all(lg["post_hoc"] for lg in UF.values()) and len({o["id"] for o in uf_rows}) == len(uf_rows)
uf_contra = sum(o["verdict"] == "contradiction" for o in uf_rows)
assert uf_contra == 0  # the paper says no contradiction was found
assert all(o["verdict"] == "matches context" for o in uf_rows)  # the paper says all outputs carried the intended reading
put("ufOutputs", str(len(uf_rows)), "Unflagged check: sampled Opus and Gemini outputs (Telugu+Tamil, default, P11-P50)", "results/unflagged-check/*.json")
put("ufUnclassified", str(sum(o["scorer"] in ("both", "neither") for o in uf_rows)), "Unflagged check: outputs the patterns labelled both or neither", "results/unflagged-check/*.json")
put("ufMatch", str(sum(o["verdict"] == "matches context" for o in uf_rows)), "Unflagged check: outputs the reader read as the context intends", "results/unflagged-check/*.json")

# Post hoc (Dec 22): blind English check of the Stage 3 passages (PREREG-stage3-english-2026-12-22.md,
# scripts/15_stage3_english.py score -> results/stage3/english-check.json).
SRC3E = "results/stage3/english-check.json"
S3E = json.loads((ROOT / SRC3E).read_text())
assert S3E["post_hoc"] and S3E["pairs"] == S3R["pairs"] and len(S3E["answers"]) == 2 * S3R["pairs"]
put("enConfirmed", str(len(S3E["confirmed"])), "Stage 3 post hoc English check: pairs with both intended readings confirmed", SRC3E)
shift = 0.0
for m, (tag, _) in S3M.items():
    a, c = S3E["rates"][m]["all"], S3E["rates"][m]["confirmed"]
    assert (a["opposite"], a["one_form"]) == (S3R["models"][m]["opposite"], S3R["models"][m]["one_form"])
    put(f"enConf{tag}Rate", pct(c["rate"]), f"Stage 3, {m}: rate on confirmed pairs only (%), post hoc", SRC3E)
    shift = max(shift, abs(float(pct(c["rate"])) - float(pct(a["rate"]))))
put("enMaxShift", f"{shift:.1f}", "Stage 3: largest change in a displayed rate when restricted to confirmed pairs (points)", SRC3E)

# Post hoc (Dec 22): whole-pair bootstrap beside the prespecified exact intervals (14_stage3_extra.py).
extra["stagethreeboot"] = []
for m, (tag, name) in S3M.items():
    r, bt = S3R["models"][m], S3X["pair_bootstrap"][m]
    exact = f"[{pct(r['ci'][0])}, {pct(r['ci'][1])}]"
    if r["opposite"]:
        assert bt and bt[1] - bt[0] < r["ci"][1] - r["ci"][0], m  # the paper says narrower for every model with an error
        boot = f"[{pct(bt[0])}, {pct(bt[1])}]"
    else:
        assert bt is None, m
        boot = "--"
    extra["stagethreeboot"].append(f"{name} & {r['opposite']}/{r['one_form']} & {pct(r['rate'])} & {exact} & {boot} \\\\")

extra["stagethree"] = []
for m, (tag, name) in S3M.items():
    r, bl = S3R["models"][m], S3X["by_lang"][m]
    pc = Counter()
    for lg in r["paired"].values():
        pc.update(lg)
    comp = sum(v for k, v in pc.items() if k != "not_comparable")
    extra["stagethree"].append(" & ".join([
        name, f"{r['pairs_with_error']}/{S3R['pairs']}", str(comp), str(pc["switch"]), str(pc["kept_exclusive"]),
        str(pc["kept_inclusive"]), str(pc["both_wrong"]), f"{bl['te']['opposite']}/{bl['te']['one_form']}",
        f"{bl['ta']['opposite']}/{bl['ta']['one_form']}", f"{r['opposite']}/{r['one_form']}", pct(r["rate"]),
        f"[{pct(r['ci'][0])}, {pct(r['ci'][1])}]"]) + " \\\\")

MS.mkdir(exist_ok=True)
(MS / "tables").mkdir(exist_ok=True)
(MS / "numbers.tex").write_text("% Generated by scripts/06_make_numbers.py. Do not edit by hand.\n"
                                "% Meanings and sources: numbers.md.\n" + "\n".join(macros) + "\n")
(MS / "numbers.md").write_text("# Paper numbers\n\nGenerated by `scripts/06_make_numbers.py`; do not edit by hand. "
                               "Sources are relative to the repository root.\n\n"
                               "| Macro | Value | Meaning | Source |\n|---|---|---|---|\n" + "\n".join(meta) + "\n")
(MS / "tables/armA.tex").write_text("% Generated by scripts/06_make_numbers.py. Do not edit by hand.\n" + "\n".join(rowsA) + "\n\\bottomrule\n")
(MS / "tables/armB.tex").write_text("% Generated by scripts/06_make_numbers.py. Do not edit by hand.\n" + "\n".join(rowsB) + "\n\\bottomrule\n")
for k, v in extra.items():
    (MS / f"tables/{k}.tex").write_text("% Generated by scripts/06_make_numbers.py. Do not edit by hand.\n" + "\n".join(v) + "\n\\bottomrule\n")
print(f"wrote {len(macros)} macros, tables/armA.tex ({len(rowsA)} rows), tables/armB.tex ({len(rowsB)} rows)")
