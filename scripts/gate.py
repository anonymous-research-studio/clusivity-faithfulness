"""Write six gate lines using the run's preflight, pilot evidence and recorded reviews."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resume_check import check, Unreadable
from runlib import rows

LABELS = ("Preflight", "Pilot", "Hard cap", "Resume test", "Output check", "Provenance")


def render(root):
    # Each review cites run-relative evidence and records a human or test verdict.
    def read(name):
        return json.loads((root / name).read_text())

    def review(key):
        entry = read("gate-evidence.json")[key]
        refs = entry["files"]
        if not refs or not all(
            (root / f).is_file() and (root / f).stat().st_size for f in refs
        ):
            return False, "missing supporting files"
        return entry["passed"] is True, ", ".join(refs)

    def evaluate(i):
        if i == 0:
            if not (root / "preflight-comparison.md").read_text().strip():
                return False, "empty comparison"
            entry = read("gate-evidence.json")["comparison"]
            files = entry.get("preflights", ["preflight.json"])
            reviewed, refs = review("comparison")
            ok = reviewed and bool(files)
            details = []
            for file in files:
                pf = read(file)
                a, b = pf["check"], pf["canary"]
                matched = all(
                    a[k] == b[k] for k in ("provider", "models", "requests_sha256")
                )
                ok &= matched and all(
                    v["verdict"] in {"warn", "pass"} for v in (pf, a, b)
                )
                details.append(f"{file} ({pf['verdict']})")
            return ok, ", ".join([*details, "preflight-comparison.md", refs])
        key = ("", "pilot", "hard_cap", "resume", "output_check", "provenance")[i]
        ok, evidence = review(key)
        if i == 2:
            return ok, evidence
        pilot = rows(root / "pilot-outputs.jsonl")
        real = bool(pilot) and all(
            r.get("made_by") and r["made_by"] != "scripted" for r in pilot
        )
        if i in (1, 3):
            result = check(root / "pilot-outputs.jsonl", root / "pilot-ids.txt")
            ok = ok and result["ok"]
        if i == 5:
            required = {
                "made_by",
                "served_model",
                "parameters",
                "seed",
                "prompt_version",
                "at",
                "settings_hash",
                "item_hash",
            }
            ok = ok and all(
                required <= r.keys() and r["made_by"] == r["served_model"]
                for r in pilot
            )
        return ok and real, f"{evidence}, pilot-outputs.jsonl"

    lines = []
    passed = True
    for i, label in enumerate(LABELS):
        try:
            ok, why = evaluate(i)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            Unreadable,
        ) as exc:
            ok, why = False, str(exc)
        passed &= ok
        lines.append(f"{i}. {label} — {'done' if ok else 'not done'} — {why}")
    return "\n".join(lines) + "\n", passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    lines, passed = render(args.run)
    (args.run / "gate.md").write_text(lines)
    print(lines, end="")
    sys.exit(0 if passed else 1)
