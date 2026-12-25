#!/usr/bin/env python3
"""Estimate the cost and wall time of a paid or long run before it starts.

Standard library only. Prints a low and a high figure for cost and time.
It refuses to run unless both prices are given explicitly (0 is allowed for
local models), so a figure from memory cannot slip in.

Two ways to give the work:

  # counts you already know
  python3 -B -I estimate.py --calls 1200 --input-tokens 900 --output-tokens 300 \
      --input-price 3 --output-price 15 --price-source "provider pricing page, 2026-11-22" \
      --concurrency 4 --seconds-per-call 6 --retry-rate 0.05 --margin 0.25

  # a JSONL of planned requests, one request per line
  python3 -B -I estimate.py --requests planned.jsonl --output-tokens 300 \
      --input-price 3 --output-price 15

In a requests file, a line's "input_tokens" and "output_tokens" fields are
used as real counts when present. Otherwise input tokens are a rough estimate:
characters of all string values (except id, custom_id and model) divided by 4.
Output tokens come from the line's "output_tokens", then --output-tokens, then
the line's "max_tokens" (a ceiling, so it overstates).

Prices are US dollars per million tokens. Exit codes: 0 printed, 2 refused or
unreadable input.
"""

import argparse
import json
import math
import sys

SKIP_KEYS = {"id", "custom_id", "model"}


class EstimateError(Exception):
    pass


def string_chars(value, key=None):
    if key in SKIP_KEYS:
        return 0
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(string_chars(v, k) for k, v in value.items())
    if isinstance(value, list):
        return sum(string_chars(v) for v in value)
    return 0


def is_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def read_requests(path, output_default):
    """Return (calls, input_tokens_total, output_tokens_total, notes)."""
    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().split("\n")
    except (OSError, UnicodeDecodeError) as exc:
        raise EstimateError(f"cannot read {path}: {exc}")
    calls = tin = tout = 0
    real_in = rough_in = 0
    out_from = {"line": 0, "flag": 0, "max_tokens": 0}
    bad = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            bad.append(n)
            continue
        if not isinstance(obj, dict):
            bad.append(n)
            continue
        calls += 1
        if is_count(obj.get("input_tokens")):
            tin += obj["input_tokens"]
            real_in += 1
        else:
            tin += math.ceil(string_chars(obj) / 4)
            rough_in += 1
        if is_count(obj.get("output_tokens")):
            tout += obj["output_tokens"]
            out_from["line"] += 1
        elif output_default is not None:
            tout += output_default
            out_from["flag"] += 1
        elif is_count(obj.get("max_tokens")):
            tout += obj["max_tokens"]
            out_from["max_tokens"] += 1
        else:
            raise EstimateError(
                f"line {n}: no output token count; give --output-tokens")
    if bad:
        shown = ", ".join(str(b) for b in bad[:10])
        raise EstimateError(f"{len(bad)} malformed line(s) in {path}: {shown}")
    if calls == 0:
        raise EstimateError(f"no requests in {path}")
    notes = []
    if real_in:
        notes.append(f"input tokens: real counts for {real_in} request(s)")
    if rough_in:
        notes.append(f"input tokens: ROUGH estimate (characters / 4) for "
                     f"{rough_in} request(s); real tokenizers can differ a lot, "
                     f"replace with real counts when possible")
    if out_from["line"]:
        notes.append(f"output tokens: from the file for {out_from['line']} request(s)")
    if out_from["flag"]:
        notes.append(f"output tokens: --output-tokens for {out_from['flag']} request(s)")
    if out_from["max_tokens"]:
        notes.append(f"output tokens: max_tokens ceiling for "
                     f"{out_from['max_tokens']} request(s) (overstates)")
    return calls, tin, tout, notes


def duration(seconds):
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def estimate(calls, input_tokens_total, output_tokens_total, input_price,
             output_price, concurrency=1, seconds_per_call=None,
             retry_rate=0.0, margin=0.25):
    """Return a dict of low/high cost and time. Prices are $ per million."""
    if input_price is None or output_price is None:
        raise EstimateError("prices missing")
    if input_price < 0 or output_price < 0:
        raise EstimateError("prices cannot be negative")
    if calls <= 0:
        raise EstimateError("calls must be positive")
    if concurrency < 1:
        raise EstimateError("concurrency must be at least 1")
    if not 0 <= retry_rate < 1:
        raise EstimateError("retry rate must be between 0 and 1 (e.g. 0.05)")
    if margin < 0:
        raise EstimateError("margin cannot be negative")
    base = (input_tokens_total * input_price
            + output_tokens_total * output_price) / 1_000_000
    result = {
        "calls": calls,
        "calls_with_retries": math.ceil(calls * (1 + retry_rate)),
        "input_tokens": input_tokens_total,
        "output_tokens": output_tokens_total,
        "cost_low": base,
        "cost_high": base * (1 + retry_rate) * (1 + margin),
        "time_low_s": None,
        "time_high_s": None,
    }
    if seconds_per_call is not None:
        if seconds_per_call <= 0:
            raise EstimateError("seconds per call must be positive")
        result["time_low_s"] = math.ceil(calls / concurrency) * seconds_per_call
        result["time_high_s"] = (math.ceil(result["calls_with_retries"] / concurrency)
                                 * seconds_per_call * (1 + margin))
    return result


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--calls", type=int, help="number of calls planned")
    src.add_argument("--requests", help="JSONL of planned requests")
    p.add_argument("--repeats", type=int, default=1,
                   help="with --requests: times each request runs (seeds, samples)")
    p.add_argument("--input-tokens", type=int, help="input tokens per call")
    p.add_argument("--output-tokens", type=int, help="output tokens per call")
    p.add_argument("--input-price", type=float, help="$ per million input tokens")
    p.add_argument("--output-price", type=float, help="$ per million output tokens")
    p.add_argument("--price-source", help="pricing page URL and date read, or 'user'")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--seconds-per-call", type=float,
                   help="measured or assumed seconds per call; time is unknown without it")
    p.add_argument("--retry-rate", type=float, default=0.0,
                   help="share of calls expected to be retried, e.g. 0.05")
    p.add_argument("--margin", type=float, default=0.25,
                   help="safety margin on the high figures, e.g. 0.25 for 25%%")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.input_price is None or args.output_price is None:
        print("REFUSED: no prices given. Pass --input-price and --output-price "
              "(US $ per million tokens) from the provider's current pricing page "
              "or from the user, and cite the page and date with --price-source. "
              "Use 0 for local models.", file=sys.stderr)
        return 2
    try:
        notes = []
        if args.requests:
            if args.repeats < 1:
                raise EstimateError("repeats must be at least 1")
            calls, tin, tout, notes = read_requests(args.requests, args.output_tokens)
            calls, tin, tout = calls * args.repeats, tin * args.repeats, tout * args.repeats
            if args.repeats > 1:
                notes.append(f"each request counted {args.repeats} times")
        else:
            if args.input_tokens is None or args.output_tokens is None:
                raise EstimateError("with --calls, give --input-tokens and --output-tokens")
            if args.input_tokens < 0 or args.output_tokens < 0:
                raise EstimateError("token counts cannot be negative")
            calls = args.calls
            tin, tout = calls * args.input_tokens, calls * args.output_tokens
            notes.append("token counts per call as given")
        r = estimate(calls, tin, tout, args.input_price, args.output_price,
                     args.concurrency, args.seconds_per_call, args.retry_rate,
                     args.margin)
    except EstimateError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    r["notes"] = notes
    r["price_source"] = args.price_source
    if args.json:
        print(json.dumps(r, indent=2))
        return 0
    print(f"Calls: {r['calls']} planned, up to {r['calls_with_retries']} with retries "
          f"(retry rate {args.retry_rate:.0%})")
    print(f"Tokens: {r['input_tokens']:,} input, {r['output_tokens']:,} output "
          f"(before retries)")
    print(f"Prices: ${args.input_price:g} input, ${args.output_price:g} output per "
          f"million tokens; source: {args.price_source or 'NOT STATED (cite page and date)'}")
    print(f"Cost: ${r['cost_low']:.2f} to ${r['cost_high']:.2f} "
          f"(high includes retries and a {args.margin:.0%} margin)")
    if r["time_low_s"] is None:
        print("Time: unknown; measure seconds per call in the pilot and rerun")
    else:
        print(f"Time: {duration(r['time_low_s'])} to {duration(r['time_high_s'])} "
              f"at concurrency {args.concurrency}, {args.seconds_per_call:g}s per call")
    for note in notes:
        print(f"Note: {note}")
    print("Not modelled: cached-input or batch discounts, rate-limit waits, "
          "long-context price tiers, and reasoning or thinking tokens unless they "
          "are inside the output count.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
