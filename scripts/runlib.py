"""Copy alongside budget_guard.py. Study-wide accounting and synchronous Messages runner."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import platform
import sys
import time
import uuid

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from budget_guard import BudgetGuard, BudgetError, parse_usage, to_decimal


class Stop(RuntimeError):
    """A guard needs attention before another call."""


# Project addition (clusivity, 2026-12-10): rate-limit (429) and overload (529) replies are not
# billed and say nothing about the item, so the runner waits and resends without spending one of
# the item's attempts. After WAIT_LIMIT waits on one item it records an ordinary service error.
WAIT_LIMIT = 8
SLEEP = time.sleep


def wait_seconds(exc, n):
    try:
        ra = float(exc.response.headers.get("retry-after"))
        if 0 < ra <= 300:
            return ra
    except (AttributeError, TypeError, ValueError):
        pass
    return min(60.0, 5.0 * 2 ** n)


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        result = []
        for line in stream:
            if not line.endswith("\n"):
                raise Stop(
                    f"Incomplete final record in {path}; reconcile before resuming"
                )
            result.append(json.loads(line))
        return result


def append(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def price_guard(model, count, price):
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise Stop("A positive counted input bound is required")
    limit = price.get("max_input_tokens")
    if "haiku-5-5" in model and limit is None:
        limit = 100_000
    if limit is not None and count > limit:
        raise Stop(
            f"{model}: {count} input tokens exceed the configured price tier ({limit})"
        )


class Ledger:
    """All writers share the lock and durable reservations beside the JSONL log."""

    def __init__(self, path, cap, price):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.price = price
        self.guard = BudgetGuard(
            self.path,
            cap,
            price["input"],
            price["output"],
            price.get("cache_write"),
            price.get("cache_read"),
        )
        self.lockfile = self.path.with_name(self.path.name + ".lock")
        self.holds = self.path.with_name(self.path.name + ".reservations.jsonl")

    def balance(self):
        paid = rows(self.path)
        if any("cost_usd" not in r for r in paid):
            raise Stop(
                "Historical usage lacks cost_usd; reconcile using each original model and dated prices"
            )
        spent = sum(
            (to_decimal(r["cost_usd"], "historical cost") for r in paid), Decimal(0)
        )
        settled = {r.get("reservation") for r in paid}
        holds = {r["reservation"]: Decimal(r["held"]) for r in rows(self.holds)}
        return spent, sum((v for k, v in holds.items() if k not in settled), Decimal(0))

    def reserve(self, item, model, tokens, maximum):
        if type(tokens) is not int or tokens <= 0:
            raise Stop("Set a positive input bound")
        if type(maximum) is not int or maximum <= 0:
            raise Stop("Set an explicit positive output limit on the wire request")
        g = self.guard
        rate = max(
            v
            for v in (g.input_price, g.cache_write_price, g.cache_read_price)
            if v is not None
        )
        amount = (tokens * rate + maximum * g.output_price) / 1_000_000
        with lock(self.lockfile):
            spent, pending = self.balance()
            blocked = rows(self.path.with_suffix(".billing-review.jsonl"))
            settled = {r.get("reservation") for r in rows(self.path)}
            if any(r["reservation"] not in settled for r in blocked):
                raise Stop(
                    "Resolve the outstanding provider charge in the billing review"
                )
            if spent + pending + amount > g.cap or spent + pending >= g.cap:
                raise Stop(
                    f"Cap {g.cap}, spent {spent}, reserved {pending}, next {amount}"
                )
            token = uuid.uuid4().hex
            append(
                self.holds,
                dict(reservation=token, held=str(amount), id=item, model=model),
            )
            return token

    def release(self, token):
        with lock(self.lockfile):
            append(self.holds, dict(reservation=token, held="0"))

    def settle(self, token, item, model, usage, **extra):
        with lock(self.lockfile):
            try:
                if extra.get("served_model") not in (None, model):
                    raise Stop("Wrong served model; reconcile its actual charge")
                u = parse_usage({"usage": usage})
                amount = self.guard.cost_of(
                    u["input"], u["output"], u["cache_write"], u["cache_read"]
                )
                if usage.get("cost") is not None:
                    amount = to_decimal(usage["cost"], "provider charge")
            except (ValueError, BudgetError, Stop) as exc:
                append(
                    self.path.with_suffix(".billing-review.jsonl"),
                    dict(reservation=token, id=item, model=model, usage=usage, **extra),
                )
                raise Stop(str(exc)) from None
            append(
                self.path,
                dict(
                    reservation=token,
                    id=item,
                    model=model,
                    usage=usage,
                    cost_usd=float(amount),
                    price=self.price,
                    **extra,
                ),
            )
        return amount


def sdk_client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise Stop("Missing ANTHROPIC_API_KEY")
    if os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_BASE_URL"):
        raise Stop("Resolve the Anthropic credential or endpoint redirect")
    from anthropic import Anthropic

    return Anthropic(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        max_retries=0,
        base_url="https://api.anthropic.com",
    )


def status(folder, planned, budget=None):
    folder = Path(folder)
    outputs = rows(folder / "outputs.jsonl")
    errors = rows(folder / "errors.jsonl")
    ids = [r["id"] for r in outputs]
    attempts = Counter(ids) + Counter(r["id"] for r in errors)
    balance = {}
    if budget:
        with lock(budget.lockfile):
            spent, held = budget.balance()
        balance = dict(study_spent_usd=float(spent), study_reserved_usd=float(held))
    return dict(
        **balance,
        planned=len(planned),
        stored=len(ids),
        missing=sorted(set(planned) - set(ids)),
        duplicates=len(ids) - len(set(ids)),
        errors=len(errors),
        retries=sum(n - 1 for n in attempts.values()),
        reasons=dict(Counter(r["reason"] for r in errors)),
        stops=rows(folder / "stops.jsonl"),
    )


def output_folder(study, stage, settings):
    folder = Path(study) / stage / digest(settings["model"])[:16]
    if "revision" in settings:
        folder /= digest(settings["revision"])[:16]
    return folder


def execute(
    study,
    settings,
    items,
    build,
    check,
    *,
    stage,
    yes=False,
    cap=None,
    simulate_crash_after=None,
    client=None,
):
    """build(item) returns the exact Messages body. check(item,text) returns JSON or raises ValueError."""
    if stage not in {"smoke", "canary", "pilot", "main"}:
        raise Stop("Unknown stage")
    smoke = stage == "smoke"
    if stage == "canary":
        items = list(items)
        if len(items) != 1:
            raise Stop("Select one canary item per model")
    if not smoke and (
        not yes
        or cap is None
        or to_decimal(cap, "cap") <= 0
        or to_decimal(cap, "cap") > to_decimal(settings["approved_cap"], "approved cap")
    ):
        raise Stop("A paid stage needs approval and its named cap")
    study = Path(study).resolve()
    folder = output_folder(study, stage, settings)
    ledger_path = study / ("smoke-usage.jsonl" if smoke else "usage.jsonl")
    with lock(folder / ".run.lock"):
        try:
            return _execute(
                folder,
                ledger_path,
                settings,
                list(items),
                build,
                check,
                smoke,
                cap,
                simulate_crash_after,
                client,
                1 if stage == "canary" else 3,
            )
        except Stop as exc:
            append(
                folder / "stops.jsonl",
                dict(at=datetime.now(timezone.utc).isoformat(), reason=str(exc)),
            )
            raise


def _execute(
    folder,
    ledger_path,
    settings,
    items,
    build,
    check,
    smoke,
    cap,
    crash,
    client,
    attempt_limit,
):
    model = settings["model"]
    config_hash = digest(settings)
    plan = {}
    for item in items:
        key = item["id"]
        if not isinstance(key, str) or not key or key in plan:
            raise Stop("Expected unique nonempty string item ids")
        body = build(item)
        if body["model"] != model:
            raise Stop("Builder changed the configured model")
        plan[key] = (item, body, digest([item, body]))
    manifest = {
        "settings_hash": config_hash,
        "items": {k: v[2] for k, v in plan.items()},
    }
    existing = rows(folder / "manifest.jsonl")
    if existing and existing != [manifest]:
        raise Stop(
            "Settings or items changed; choose a new output directory and retain the study ledger"
        )
    if not existing:
        if any((folder / f).exists() for f in ("outputs.jsonl", "errors.jsonl")):
            raise Stop("Existing rows have no manifest")
        append(folder / "manifest.jsonl", manifest)
    outputs = rows(folder / "outputs.jsonl")
    errors = rows(folder / "errors.jsonl")
    closed = {
        r.get("reservation")
        for r in outputs + errors + rows(folder / "rejected.jsonl") + rows(folder / "waited.jsonl")
    }
    if any(r["reservation"] not in closed for r in rows(folder / "started.jsonl")):
        raise Stop(
            "Interrupted during a request; reconcile the provider receipt before resubmission"
        )
    for row in outputs + errors:
        if row.get("settings_hash") != config_hash or row.get("item_hash") != manifest[
            "items"
        ].get(row["id"]):
            raise Stop(
                "Existing records do not match the frozen settings and item hashes"
            )
    completed = {r["id"] for r in outputs}
    attempts = Counter(r["id"] for r in errors)
    history = sorted(outputs + errors, key=lambda r: r["at"])
    streak = 0
    for row in history:
        streak = streak + 1 if "reason" in row else 0
    estimate = to_decimal(settings["estimate_per_call"], "estimate")
    price = settings["price"]
    budget = Ledger(ledger_path, cap or 1, price)
    prior = [
        Decimal(str(r["cost_usd"]))
        for r in rows(ledger_path)
        if r.get("model") == model and r.get("settings_hash") == config_hash
    ]

    def check_stop():
        if streak >= 10:
            raise Stop("Ten consecutive failures")
        if len(prior) >= 20 and sum(prior) > Decimal("1.5") * estimate * len(prior):
            raise Stop(
                "Mean cost exceeds 1.5x estimate; re-estimate and obtain approval"
            )

    check_stop()
    saved = 0
    for key, (item, body, item_hash) in plan.items():
        if key in completed:
            continue
        waits = 0
        while attempts[key] < attempt_limit:
            reason = None
            meta = dict(
                id=key,
                settings_hash=config_hash,
                item_hash=item_hash,
                at=datetime.now(timezone.utc).isoformat(),
                model=model,
                seed=settings["seed"],
                prompt_version=settings["prompt_version"],
                parameters={
                    k: body[k]
                    for k in (
                        "max_tokens",
                        "temperature",
                        "top_p",
                        "top_k",
                        "thinking",
                        "output_config",
                    )
                    if k in body
                },
                python=platform.python_version(),
                host=platform.platform(),
                commit=settings["commit"],
            )
            if smoke:
                text, ended, served = item["scripted_reply"], "end_turn", "scripted"
                meta.update(request_id=None, sdk=None)
            else:
                if client is None:
                    client = sdk_client()
                try:
                    meta["sdk"] = version("anthropic")
                except PackageNotFoundError:
                    meta["sdk"] = None
                # Count the same body, excluding generation-only parameters.
                counted = {
                    k: body[k]
                    for k in (
                        "model",
                        "messages",
                        "system",
                        "tools",
                        "tool_choice",
                        "thinking",
                        "output_config",
                    )
                    if k in body
                }
                if any(
                    k in body
                    for k in (
                        "extra_headers",
                        "extra_body",
                        "extra_query",
                        "service_tier",
                    )
                ) or any(
                    t.get("type", "custom") != "custom" for t in body.get("tools", [])
                ):
                    raise Stop("This runner prices standard Messages token usage only")
                try:
                    count = client.messages.count_tokens(**counted).input_tokens
                except Exception as exc:
                    raise Stop(
                        f"Free token count failed ({getattr(exc, 'status_code', type(exc).__name__)})"
                    ) from None
                bound = math.ceil(count * 1.15)
                price_guard(model, bound, price)
                wire = json.dumps(body)
                if '"cache_control"' in wire:
                    if (
                        price.get("cache_write") is None
                        or price.get("cache_read") is None
                    ):
                        raise Stop("Supply cache rates for cached requests")
                    if '"1h"' in wire:
                        raise Stop("Separate 1h cache pricing is required")
                token = budget.reserve(key, model, bound, body["max_tokens"])
                meta["reservation"] = token
                append(folder / "started.jsonl", dict(id=key, reservation=token))
                try:
                    reply = client.messages.create(**body)
                except Exception as exc:
                    code = getattr(exc, "status_code", None)
                    if (
                        code in (400, 401, 402, 403, 404, 413, 422)
                        or "credit balance" in str(exc).lower()
                    ):
                        budget.release(token)
                        append(
                            folder / "rejected.jsonl", dict(id=key, reservation=token)
                        )
                        raise Stop(f"Account or request rejected ({code})") from None
                    if code in (429, 529) and waits < WAIT_LIMIT:
                        budget.release(token)
                        pause = wait_seconds(exc, waits)
                        append(folder / "waited.jsonl", dict(id=key, reservation=token, code=code,
                                                             seconds=pause, at=datetime.now(timezone.utc).isoformat()))
                        waits += 1
                        SLEEP(pause)
                        continue
                    if code in (429, 529):
                        budget.release(token)
                    # Unknown billing after a timeout retains the full reservation.
                    reason = f"service error ({code})"
                else:
                    usage = reply.usage.model_dump()
                    served, ended = reply.model, reply.stop_reason
                    meta.update(
                        request_id=reply.id, served_model=served, stop_reason=ended
                    )
                    try:
                        actual = budget.settle(
                            token,
                            key,
                            model,
                            usage,
                            settings_hash=config_hash,
                            served_model=served,
                            at=meta["at"],
                        )
                    except Stop as exc:
                        append(folder / "errors.jsonl", dict(meta, reason=str(exc)))
                        raise
                    prior.append(actual)
                    text = "".join(b.text for b in reply.content if b.type == "text")
            if reason is None:
                if ended != "end_turn" or not text.strip():
                    reason = ended if ended != "end_turn" else "empty reply"
                else:
                    try:
                        answer = check(item, text)
                    except ValueError:
                        reason = "invalid reply"
            if reason:
                append(folder / "errors.jsonl", dict(meta, reason=reason))
                attempts[key] += 1
                streak += 1
                check_stop()
                continue
            append(
                folder / "outputs.jsonl",
                dict(
                    meta,
                    answer=answer,
                    made_by=served,
                    served_model=served,
                    stop_reason=ended,
                ),
            )
            streak = 0
            saved += 1
            if crash and saved >= crash:
                raise Stop("Simulated interruption after durable output")
            check_stop()
            break
    return status(folder, plan, budget)


def main():
    import importlib.util

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "canary", "pilot", "main", "status"])
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument(
        "--project", type=Path, help="module defining build(item) and check(item,text)"
    )
    parser.add_argument(
        "--report-stage", choices=["smoke", "canary", "pilot", "main"], default="pilot"
    )
    parser.add_argument("--max-cost")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--simulate-crash-after", type=int)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    items = rows(args.items)
    if args.stage == "status":
        folder = output_folder(args.study, args.report_stage, settings)
        path = args.study / (
            "smoke-usage.jsonl" if args.report_stage == "smoke" else "usage.jsonl"
        )
        budget = Ledger(path, settings["approved_cap"], settings["price"])
        result = status(folder, [i["id"] for i in items], budget)
    else:
        if not args.project:
            parser.error("--project is required to execute a stage")
        sys.path.insert(0, str(args.project.resolve().parent))
        spec = importlib.util.spec_from_file_location("project", args.project)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = execute(
            args.study,
            settings,
            items,
            module.build,
            module.check,
            stage=args.stage,
            cap=args.max_cost,
            yes=args.yes,
            simulate_crash_after=args.simulate_crash_after,
        )
    print(json.dumps(result, indent=2))
    return int(bool(result["missing"] or result["duplicates"]))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Stop, BudgetError) as exc:
        sys.exit(f"STOP: {exc}")
