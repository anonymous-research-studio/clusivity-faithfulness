#!/usr/bin/env python3
"""Hard cost cap for paid API runs, counted from the usage the API reports.

Standard library only. The guard reads a usage log (JSONL, one line per
finished call) and prices, adds up what was spent, and says whether the next
call fits under the cap. It stops before the cap is exceeded, never after.

Usage log lines. Any of these shapes is accepted:
  {"id": "item-7", "input_tokens": 812, "output_tokens": 240}
  {"id": "item-7", "usage": {"input_tokens": 812, "output_tokens": 240,
                             "cache_creation_input_tokens": 0,
                             "cache_read_input_tokens": 0}}
  {"id": "item-7", "usage": {"prompt_tokens": 812, "completion_tokens": 240}}
  {"id": "item-7", "cost_usd": 0.0061}   (a cost the provider reported)
Write the numbers the API response reports, never an estimate. Never write
API keys, headers or request bodies to the log.

Use from a project's runner, before each request:

  import sys; sys.path.insert(0, "scripts")
  from budget_guard import BudgetGuard, BudgetExceeded

  guard = BudgetGuard("results/study/usage.jsonl", cap_usd="20",
                      input_price="3", output_price="15", create=True)
  for item in items:
      guard.require(next_input_tokens=1200, next_output_tokens=max_tokens)
      response = call_api(item)                  # the project's own code
      guard.record(item["id"], response_usage_as_dict)

require() raises BudgetExceeded when the next call could take the total over
the cap. Pass the largest output the call can produce (max_tokens), not a
typical one. With several calls in flight, pass in_flight=N so the check
covers all of them, and share one guard object (it holds a lock).

CLI, for a shell runner or a progress check:

  python3 -B -I budget_guard.py --log usage.jsonl --cap 20 \
      --input-price 3 --output-price 15 --next-input 1200 --next-output 400

Without --next-input/--next-output the CLI assumes the next call costs as much
as the most expensive call logged so far. Prices are US $ per million tokens.

Exit codes: 0 OK (prints "OK spent X of cap Y"), 1 STOP (the next call would
exceed the cap, or the cap is already reached), 2 cannot count (missing or
malformed log, missing prices, cache tokens without cache prices). A runner
must treat any nonzero exit as stop.
"""

import argparse
import json
import os
import sys
import threading
import time
from decimal import Decimal, InvalidOperation

MILLION = Decimal(1_000_000)


class BudgetError(Exception):
    """The spend cannot be counted, so the guard fails closed."""


class BudgetExceeded(Exception):
    """The next call could take the total over the cap."""


def to_decimal(value, name, required=True):
    if value is None:
        if required:
            raise BudgetError(f"{name} is required")
        return None
    try:
        d = Decimal(str(value))
    except InvalidOperation:
        raise BudgetError(f"{name} is not a number: {value!r}")
    if not d.is_finite() or d < 0:
        raise BudgetError(f"{name} must be a non-negative number: {value!r}")
    return d


def _count(d, *keys):
    for k in keys:
        v = d.get(k)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{k} is not a non-negative integer")
        return v
    return None


def parse_usage(obj):
    """Return a dict with input, output, cache_write, cache_read, cost (or None)."""
    if not isinstance(obj, dict):
        raise ValueError("not a JSON object")
    if "cost_usd" in obj:
        c = obj["cost_usd"]
        if isinstance(c, bool) or not isinstance(c, (int, float)) or c < 0:
            raise ValueError("cost_usd is not a non-negative number")
        return {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0,
                "cost": Decimal(str(c))}
    src = obj.get("usage") if isinstance(obj.get("usage"), dict) else obj
    tin = _count(src, "input_tokens", "prompt_tokens")
    tout = _count(src, "output_tokens", "completion_tokens")
    if tin is None or tout is None:
        raise ValueError("no input and output token counts")
    return {"input": tin, "output": tout,
            "cache_write": _count(src, "cache_creation_input_tokens") or 0,
            "cache_read": _count(src, "cache_read_input_tokens") or 0,
            "cost": None}


class Status:
    def __init__(self, ok, spent, next_cost, cap, calls, reason=""):
        self.ok, self.spent, self.next_cost = ok, spent, next_cost
        self.cap, self.calls, self.reason = cap, calls, reason

    @property
    def remaining(self):
        return self.cap - self.spent

    def message(self):
        money = lambda d: f"${d:.4f}"
        if self.ok:
            return (f"OK spent {money(self.spent)} of cap {money(self.cap)} "
                    f"({self.calls} calls logged); next up to {money(self.next_cost)}; "
                    f"{money(self.remaining)} left")
        return (f"STOP spent {money(self.spent)} of cap {money(self.cap)} "
                f"({self.calls} calls logged); {self.reason}")


class BudgetGuard:
    def __init__(self, log_path, cap_usd, input_price, output_price,
                 cache_write_price=None, cache_read_price=None, create=False):
        self.log_path = str(log_path)
        self.cap = to_decimal(cap_usd, "cap")
        if self.cap <= 0:
            raise BudgetError("cap must be above zero")
        self.input_price = to_decimal(input_price, "input price")
        self.output_price = to_decimal(output_price, "output price")
        self.cache_write_price = to_decimal(cache_write_price, "cache write price", False)
        self.cache_read_price = to_decimal(cache_read_price, "cache read price", False)
        self._lock = threading.Lock()
        if create and not os.path.exists(self.log_path):
            parent = os.path.dirname(self.log_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            open(self.log_path, "a", encoding="utf-8").close()

    def cost_of(self, input_tokens, output_tokens, cache_write=0, cache_read=0):
        cost = (Decimal(input_tokens) * self.input_price
                + Decimal(output_tokens) * self.output_price)
        for tokens, price, name in ((cache_write, self.cache_write_price, "cache write"),
                                    (cache_read, self.cache_read_price, "cache read")):
            if tokens:
                if price is None:
                    raise BudgetError(f"log has {name} tokens but no {name} price; "
                                      f"give it so the spend is not undercounted")
                cost += Decimal(tokens) * price
        return cost / MILLION

    def _usage_cost(self, u):
        if u["cost"] is not None:
            return u["cost"]
        return self.cost_of(u["input"], u["output"], u["cache_write"], u["cache_read"])

    def read(self):
        """Return (spent, calls, most expensive call). Raises BudgetError."""
        try:
            with open(self.log_path, encoding="utf-8") as fh:
                lines = fh.read().split("\n")
        except FileNotFoundError:
            raise BudgetError(f"usage log not found: {self.log_path} "
                              f"(create it empty before the first call)")
        except (OSError, UnicodeDecodeError) as exc:
            raise BudgetError(f"cannot read usage log: {exc}")
        spent, calls, top = Decimal(0), 0, Decimal(0)
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                u = parse_usage(json.loads(line))
            except (json.JSONDecodeError, ValueError) as exc:
                raise BudgetError(f"usage log line {n} is malformed ({exc}); "
                                  f"cannot count spend, fix it before going on")
            c = self._usage_cost(u)
            spent += c
            calls += 1
            top = max(top, c)
        return spent, calls, top

    def spent(self):
        return self.read()[0]

    def check(self, next_input_tokens=None, next_output_tokens=None, in_flight=1):
        """Return a Status. Without token counts, the next call is assumed to
        cost as much as the most expensive call logged so far."""
        if in_flight < 1:
            raise BudgetError("in_flight must be at least 1")
        with self._lock:
            spent, calls, top = self.read()
        if next_input_tokens is None and next_output_tokens is None:
            if calls == 0:
                raise BudgetError("empty log: give the next call's input and "
                                  "output tokens (use max_tokens for output)")
            one = top
        else:
            one = self.cost_of(next_input_tokens or 0, next_output_tokens or 0)
        next_cost = one * in_flight
        if spent >= self.cap:
            return Status(False, spent, next_cost, self.cap, calls, "cap reached")
        if spent + next_cost > self.cap:
            return Status(False, spent, next_cost, self.cap, calls,
                          f"next {in_flight} call(s) up to ${next_cost:.4f} "
                          f"would exceed the cap")
        return Status(True, spent, next_cost, self.cap, calls)

    def require(self, next_input_tokens=None, next_output_tokens=None, in_flight=1):
        status = self.check(next_input_tokens, next_output_tokens, in_flight)
        if not status.ok:
            raise BudgetExceeded(status.message())
        return status

    def record(self, call_id, usage, cost_usd=None, **extra):
        """Append one call's reported usage. `usage` is the API's usage dict
        (or an object with those attributes). Only the counts are written.
        Pass cost_usd when the provider reports the charge itself. Extra
        fields (model id, attempt number) must never hold keys or headers."""
        keys = ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens",
                "cache_creation_input_tokens", "cache_read_input_tokens")
        if isinstance(usage, dict):
            raw = {k: usage[k] for k in keys if usage.get(k) is not None}
        else:
            raw = {k: getattr(usage, k) for k in keys
                   if getattr(usage, k, None) is not None}
        try:
            u = parse_usage({"usage": raw})  # refuse to write a line it cannot count
        except ValueError as exc:
            raise BudgetError(f"usage for {call_id!r} cannot be counted: {exc}")
        line = {"id": call_id, "input_tokens": u["input"], "output_tokens": u["output"],
                "cache_creation_input_tokens": u["cache_write"],
                "cache_read_input_tokens": u["cache_read"],
                "logged_at": time.time(), **extra}
        amount = self._usage_cost(u) if cost_usd is None else to_decimal(cost_usd, "cost_usd")
        line["cost_usd"] = float(amount)
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())


def main(argv=None):
    p = argparse.ArgumentParser(description="Check spend against a hard cap.")
    p.add_argument("--log", required=True, help="usage log (JSONL)")
    p.add_argument("--cap", required=True, help="hard cap in US $")
    p.add_argument("--input-price", help="$ per million input tokens")
    p.add_argument("--output-price", help="$ per million output tokens")
    p.add_argument("--cache-write-price", help="$ per million cache-write tokens")
    p.add_argument("--cache-read-price", help="$ per million cache-read tokens")
    p.add_argument("--next-input", type=int, help="input tokens of the next call")
    p.add_argument("--next-output", type=int,
                   help="largest output of the next call (max_tokens)")
    p.add_argument("--in-flight", type=int, default=1,
                   help="calls that may run before the next check")
    args = p.parse_args(argv)
    if args.input_price is None or args.output_price is None:
        print("CANNOT COUNT: give --input-price and --output-price ($ per million "
              "tokens) from the provider's current pricing page or the user.",
              file=sys.stderr)
        return 2
    try:
        guard = BudgetGuard(args.log, args.cap, args.input_price, args.output_price,
                            args.cache_write_price, args.cache_read_price)
        status = guard.check(args.next_input, args.next_output, args.in_flight)
    except BudgetError as exc:
        print(f"CANNOT COUNT: {exc}", file=sys.stderr)
        return 2
    print(status.message())
    return 0 if status.ok else 1


if __name__ == "__main__":
    sys.exit(main())
