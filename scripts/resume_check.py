#!/usr/bin/env python3
"""Check a run's output JSONL against the planned ids after a stop or restart.

Standard library only. Reports duplicate ids, gaps (planned ids with no
output), ids that were not planned, and malformed lines. The verdict is
printed first and again last.

  python3 -B -I resume_check.py outputs.jsonl planned_ids.txt
  python3 -B -I resume_check.py outputs.jsonl planned_ids.txt --in-progress

The planned id file has one id per line; a line may also be a JSON object
with the id field (so a planned-requests JSONL works too). Blank lines are
ignored. Ids are compared as strings, so 7 and "7" are the same id.

--in-progress reports gaps as "not done yet" without failing, for a check
while the run is still going. Duplicates and malformed lines still fail.

Exit codes: 0 PASS, 1 FAIL, 2 a file is missing or unreadable.
"""

import argparse
import json
import sys
from collections import OrderedDict


class Unreadable(Exception):
    pass


def read_lines(path):
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise Unreadable(f"cannot read {path}: {exc}")
    return text.split("\n"), (text != "" and not text.endswith("\n"))


def id_of(obj, field):
    if not isinstance(obj, dict) or field not in obj:
        return None
    value = obj[field]
    if value is None or isinstance(value, (dict, list, bool)):
        return None
    return str(value)


def load_plan(path, field):
    lines, _ = read_lines(path)
    plan, repeated = [], []
    seen = set()
    for line in lines:
        s = line.strip()
        if not s:
            continue
        pid = s
        if s.startswith("{"):
            try:
                pid = id_of(json.loads(s), field)
            except json.JSONDecodeError:
                pid = None
            if pid is None:
                raise Unreadable(f"planned id line is not readable: {s[:80]}")
        if pid in seen:
            repeated.append(pid)
            continue
        seen.add(pid)
        plan.append(pid)
    return plan, repeated


def check(output_path, plan_path, field="id", in_progress=False):
    plan, plan_repeats = load_plan(plan_path, field)
    lines, no_final_newline = read_lines(output_path)
    where = OrderedDict()
    malformed = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            last = n == len(lines) and no_final_newline
            malformed.append((n, "not valid JSON" +
                              ("; last line with no newline, likely cut off mid-write"
                               if last else "")))
            continue
        oid = id_of(obj, field)
        if oid is None:
            malformed.append((n, f"no usable '{field}' field"))
            continue
        where.setdefault(oid, []).append(n)
    planned = set(plan)
    duplicates = {k: v for k, v in where.items() if len(v) > 1}
    gaps = [pid for pid in plan if pid not in where]
    unexpected = [k for k in where if k not in planned]
    done = sum(1 for pid in plan if pid in where)
    problems = []
    if duplicates:
        problems.append(f"{len(duplicates)} duplicate id(s)")
    if gaps and not in_progress:
        problems.append(f"{len(gaps)} gap(s)")
    if malformed:
        problems.append(f"{len(malformed)} malformed line(s)")
    if unexpected:
        problems.append(f"{len(unexpected)} id(s) not in the plan")
    if plan_repeats:
        problems.append(f"{len(plan_repeats)} id(s) repeated in the plan")
    return {"plan": plan, "plan_repeats": plan_repeats, "done": done,
            "duplicates": duplicates, "gaps": gaps, "unexpected": unexpected,
            "malformed": malformed, "problems": problems,
            "in_progress": in_progress, "ok": not problems}


def verdict(r):
    if r["ok"]:
        extra = (f"; {len(r['gaps'])} not done yet" if r["in_progress"] and r["gaps"]
                 else "")
        return f"VERDICT: PASS ({r['done']} of {len(r['plan'])} planned ids done{extra})"
    return (f"VERDICT: FAIL ({', '.join(r['problems'])}; "
            f"{r['done']} of {len(r['plan'])} planned ids done)")


def shown(items, limit=20):
    items = list(items)
    text = ", ".join(str(i) for i in items[:limit])
    return text + (f", ... ({len(items) - limit} more)" if len(items) > limit else "")


def main(argv=None):
    p = argparse.ArgumentParser(description="Check outputs for duplicates, gaps "
                                            "and malformed lines.")
    p.add_argument("outputs", help="output JSONL, one record per line")
    p.add_argument("planned_ids", help="planned ids, one per line (or JSONL)")
    p.add_argument("--id-field", default="id", help="id field name (default: id)")
    p.add_argument("--in-progress", action="store_true",
                   help="the run is still going: gaps do not fail")
    args = p.parse_args(argv)
    try:
        r = check(args.outputs, args.planned_ids, args.id_field, args.in_progress)
    except Unreadable as exc:
        print(f"VERDICT: UNREADABLE ({exc})")
        return 2
    print(verdict(r))
    if r["duplicates"]:
        print(f"Duplicates ({len(r['duplicates'])}):")
        for k, v in list(r["duplicates"].items())[:20]:
            print(f"  {k}: {len(v)} times, lines {shown(v, 10)}")
    if r["gaps"]:
        label = "Not done yet" if r["in_progress"] else "Gaps"
        print(f"{label} ({len(r['gaps'])}): {shown(r['gaps'])}")
    if r["malformed"]:
        print(f"Malformed lines ({len(r['malformed'])}):")
        for n, why in r["malformed"][:20]:
            print(f"  line {n}: {why}")
    if r["unexpected"]:
        print(f"Not in the plan ({len(r['unexpected'])}): {shown(r['unexpected'])}")
    if r["plan_repeats"]:
        print(f"Repeated in the plan ({len(r['plan_repeats'])}): "
              f"{shown(r['plan_repeats'])}")
    print(verdict(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
