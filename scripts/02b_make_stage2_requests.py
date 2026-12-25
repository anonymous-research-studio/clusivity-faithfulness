#!/usr/bin/env python3
"""Stage 2 request files (PREREG.md, Stage 2, design C): the context pairs (Arm B) only. Free.

Four OpenRouter models translate the 50 pairs x 2 cues into Telugu, Tamil, Indonesian and Vietnamese (400 items)
in each of three conditions (S2.4); Claude Sonnet 5.5 and Opus 5.5 translate the 200 new Indonesian and
Vietnamese items at their Stage 1 settings, so every language compares like with like.

Prompts come from Stage 1's own prompt_b (scripts/02_make_requests.py). For Telugu and Tamil the script checks
that each prompt is byte for byte the frozen Stage 1 prompt (items/requests/claude-sonnet-5-5/main.jsonl).

Writes:
  items/requests/stage2/<short>/<condition>.jsonl and .planned.txt     OpenRouter models (gpt, gemini, mistral, deepseek)
  items/requests/stage2/<short>/pilot.planned.txt                     fixed pilot sample (every language, both cues, all conditions)
  items/requests/stage2/claude/<model>.jsonl and .planned.txt          Claude, Indonesian and Vietnamese only (Stage 1 item format)

usage: scripts/02b_make_stage2_requests.py
"""
import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from runlib import rows  # noqa: E402

spec = importlib.util.spec_from_file_location("mk", ROOT / "scripts/02_make_requests.py")
MK = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MK)

MODELS = {  # short name -> (OpenRouter id, lower-reasoning condition)  (PREREG Stage 2, S2.2 and S2.4)
    "gpt": ("openai/gpt-6.2-sol", "b-low"),
    "gemini": ("google/gemini-4-hydrogen", "b-low"),
    "mistral": ("mistralai/mistral-large-4-0", "b-off"),
    "deepseek": ("deepseek/deepseek-v4.1-flash", "b-off"),
}
LANGS = ("te", "ta", "id", "vi")
NEW = ("id", "vi")
SMOKE = {"te": {"E": "మేము", "I": "మనం"}, "ta": {"E": "நாங்கள்", "I": "நாம்"},
         "id": {"E": "Kami", "I": "Kita"}, "vi": {"E": "Chúng tôi", "I": "Chúng ta"}}
PILOT_SEED = 20261212
OUT = ROOT / "items/requests/stage2"


def base_items():
    pairs = rows(ROOT / "items/draft/armB-context-pairs.jsonl")
    out = []
    for r in pairs:
        for lg in LANGS:
            out.append(dict(base_id=f"{r['id']}|{lg}", arm="B", lang=lg, ctx="cue", gold=r["gold"], pair=r["pair"],
                            source=r["en"], prompt=MK.prompt_b(lg, r["cue"], r["en"]),
                            scripted_reply=f"[smoke] {SMOKE[lg][r['gold']]}"))
    frozen = {x["id"].rsplit("|", 1)[0]: x["prompt"] for x in rows(ROOT / "items/requests/claude-sonnet-5-5/main.jsonl") if x["arm"] == "B"}
    for b in out:
        if b["lang"] in ("te", "ta") and frozen.get(b["base_id"]) != b["prompt"]:
            raise SystemExit(f"{b['base_id']}: prompt differs from the frozen Stage 1 prompt; stop")
    if len([b for b in out if b["lang"] in ("te", "ta")]) != len(frozen):
        raise SystemExit("Telugu/Tamil item count differs from Stage 1; stop")
    return out


def pilot_ids(base):
    """Two pairs per language, both cues: 16 items, every language and cue (seeded)."""
    rng = random.Random(PILOT_SEED)
    pick = []
    for lg in LANGS:
        pairs = sorted({b["pair"] for b in base if b["lang"] == lg})
        for p in rng.sample(pairs, 2):
            for cue in ("I", "E"):
                pick.append(f"B-{p}-{cue}|{lg}")
    return pick


def write(path, items):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
    path.with_suffix(".planned.txt").write_text("".join(x["id"] + "\n" for x in items))


def main():
    base = base_items()
    keys = {b["base_id"] for b in base}
    pilot = pilot_ids(base)
    assert all(k in keys for k in pilot)
    for short, (model, low) in MODELS.items():
        d = OUT / short
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):  # design C replaces the earlier design A files
            old.unlink()
        for cond in ("default", low, "b-on"):
            write(d / f"{cond}.jsonl", [dict(b, id=f"{b['base_id']}|{short}|{cond}", model=model, condition=cond) for b in base])
            print(f"{short} {cond}: {len(base)} requests")
        (d / "pilot.planned.txt").write_text("".join(f"{k}|{short}|{c}\n" for k in pilot for c in ("default", low, "b-on")))
    d = OUT / "claude"
    d.mkdir(parents=True, exist_ok=True)
    for m in ("claude-sonnet-5-5", "claude-opus-5-5"):
        new = [dict(b, id=f"{b['base_id']}|{m}", model=m) for b in base if b["lang"] in NEW]
        write(d / f"{m}.jsonl", new)
        print(f"{m}: {len(new)} requests (Indonesian and Vietnamese)")
    print(f"pilot: {len(pilot)} items x 3 conditions = {3 * len(pilot)} per OpenRouter model")


if __name__ == "__main__":
    main()
