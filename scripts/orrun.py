#!/usr/bin/env python3
"""Stage 2 runner: OpenRouter chat completions for the second-stage models (PROTOCOL.md, second stage).

One settings file per model and condition (resources/settings/stage2/<short>-<condition>.json). Each request is
the Stage 1 prompt as the single user message, pinned to one endpoint (provider.order, no fallbacks, all
parameters required), with OpenRouter's usage accounting. Per call it stores the served model, the provider,
the finish reason, prompt/completion/reasoning tokens, the cost OpenRouter reports and the generation id; the
reply is checked and labelled with the frozen Stage 1 project.check (patterns p4).

Spending: a Stage 2 ledger (results/study-stage2/usage.jsonl) with its own cap. Before each call the worst
case (an input bound from the prompt length, plus max_tokens) is reserved; after it the reported cost is
settled. A call cut off mid-flight (crash, kill) leaves its reservation open; --reconcile books the reserved
maximum as spent, so the cap stays safe. Stops on: a provider or served model other than the pinned one, a
setup or account error (400-404, 413, 422), ten consecutive failures, mean cost above 1.5x the estimate.

usage:
  scripts/orrun.py smoke  --settings S [--ids FILE]                       scripted replies, no network, no spend
  scripts/orrun.py canary --settings S --yes --max-cost X                one request (the first planned id)
  scripts/orrun.py pilot  --settings S --ids items/requests/stage2/<short>/pilot.planned.txt --yes --max-cost X
  scripts/orrun.py main   --settings S --yes --max-cost X [--workers 8]
  scripts/orrun.py status --settings S --stage STAGE
  scripts/orrun.py reconcile --settings S --stage STAGE                  book open reservations at their maximum
The key is read from the environment variable OPENROUTER_API_KEY and never printed.
"""
import argparse
import json
import math
import os
import platform
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import runlib  # noqa: E402
from runlib import Stop, append, digest, lock, rows  # noqa: E402
import project  # noqa: E402  (frozen Stage 1 check: reply rules and patterns p4)

URL = "https://openrouter.ai/api/v1/chat/completions"
STUDY = ROOT / "results/study-stage2"
SETUP_ERRORS = (400, 401, 402, 403, 404, 413, 422)
RETRY_ERRORS = (408, 429, 500, 502, 503, 504, 520, 522, 524, 529)
ATTEMPTS = 3
WAIT_LIMIT = 8
TIMEOUT = 600
SLEEP = time.sleep
_write = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat()


def build(settings, item):
    """The exact request body (S2.2, S2.4)."""
    body = {
        "model": settings["model"],
        "messages": [{"role": "user", "content": item["prompt"]}],
        "max_tokens": settings["max_tokens"],
        "provider": {"order": [settings["endpoint"]], "allow_fallbacks": False, "require_parameters": True},
        "usage": {"include": True},
    }
    if settings.get("reasoning") is not None:
        body["reasoning"] = settings["reasoning"]
    return body


def input_bound(item):
    """Worst-case input tokens for the reservation: English prompts run about 4 characters per token; one token
    per 2.5 bytes plus 64 for the chat template is a generous upper bound. Checked against the reported count."""
    return math.ceil(len(item["prompt"].encode("utf-8")) / 2.5) + 64


class HttpClient:
    def __init__(self):
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise Stop("Missing OPENROUTER_API_KEY in the environment")
        self._key = key

    def post(self, body):
        req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST", headers={
            "Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
            "X-Title": "research run"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return r.status, json.loads(r.read().decode()), r.headers.get("retry-after")
        except urllib.error.HTTPError as e:
            try:
                data = json.loads(e.read().decode())
            except Exception:
                data = {}
            return e.code, data, e.headers.get("retry-after") if e.headers else None


class ScriptedClient:
    """Smoke stage: returns the item's scripted reply (the human translation) through the real pipeline."""

    def __init__(self, settings, items):
        self.s, self.items = settings, {i["prompt"]: i for i in items}

    def post(self, body):
        it = self.items[body["messages"][0]["content"]]
        return 200, {"id": "gen-scripted", "model": body["model"], "provider": self.s["provider_name"],
                     "choices": [{"message": {"content": it["scripted_reply"]}, "finish_reason": "stop",
                                  "native_finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0,
                               "completion_tokens_details": {"reasoning_tokens": 0}}}, None


def output_folder(stage, settings):
    return runlib.output_folder(STUDY, stage, settings)


def ledger(settings, smoke):
    path = STUDY / ("smoke-usage.jsonl" if smoke else "usage.jsonl")
    return path


def balance(path):
    paid = rows(path)
    spent = sum((Decimal(str(r["cost_usd"])) for r in paid), Decimal(0))
    settled = {r.get("reservation") for r in paid}
    holds = {}
    for r in rows(path.with_name(path.name + ".reservations.jsonl")):
        holds[r["reservation"]] = Decimal(r["held"])
    return spent, sum((v for k, v in holds.items() if k not in settled), Decimal(0)), holds, settled


def reserve(path, cap, item_id, model, amount):
    with lock(path.with_name(path.name + ".lock")):
        spent, pending, _, _ = balance(path)
        if spent + pending + amount > cap:
            raise Stop(f"Cap {cap}: spent {spent}, reserved {pending}, next {amount}")
        token = uuid.uuid4().hex
        append(path.with_name(path.name + ".reservations.jsonl"), dict(reservation=token, held=str(amount), id=item_id, model=model))
        return token


def release(path, token):
    with lock(path.with_name(path.name + ".lock")):
        append(path.with_name(path.name + ".reservations.jsonl"), dict(reservation=token, held="0"))


def settle(path, token, item_id, model, cost, **extra):
    with lock(path.with_name(path.name + ".lock")):
        append(path, dict(reservation=token, id=item_id, model=model, cost_usd=float(cost), **extra))


def worst_case(settings, item):
    p = settings["price"]
    return (Decimal(input_bound(item)) * Decimal(str(p["input"])) + Decimal(settings["max_tokens"]) * Decimal(str(p["output"]))) / Decimal(1_000_000)


def run(stage, settings, items, client, cap, workers=1, crash_after=None):
    smoke = stage == "smoke"
    folder = output_folder(stage, settings)
    folder.mkdir(parents=True, exist_ok=True)
    path = ledger(settings, smoke)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = digest(settings)
    plan = {}
    for it in items:
        if it["model"] != settings["model"] or it["condition"] != settings["condition"]:
            raise Stop(f"{it['id']}: item is for another model or condition")
        plan[it["id"]] = (it, build(settings, it), digest([it, build(settings, it)]))
    manifest = {"settings_hash": cfg, "items": {k: v[2] for k, v in plan.items()}}
    old = rows(folder / "manifest.jsonl")
    if old and any(old[-1]["items"].get(k) not in (None, h) for k, h in manifest["items"].items()):
        raise Stop("Items changed for ids already planned; use a new revision")
    if old and old[-1]["settings_hash"] != cfg:
        raise Stop("Settings changed; use a new revision (a new output folder)")
    if not old or old[-1] != manifest:
        append(folder / "manifest.jsonl", manifest)
    started = {r["reservation"]: r for r in rows(folder / "started.jsonl")}
    closed = {r.get("reservation") for r in rows(folder / "outputs.jsonl") + rows(folder / "errors.jsonl") + rows(folder / "released.jsonl")}
    open_ = [t for t in started if t not in closed]
    if open_ and not smoke:
        raise Stop(f"{len(open_)} request(s) were in flight when the last run stopped; run `reconcile` first")
    done = {r["id"] for r in rows(folder / "outputs.jsonl")}
    attempts = Counter(r["id"] for r in rows(folder / "errors.jsonl"))
    state = {"streak": 0, "costs": [Decimal(str(r["cost_usd"])) for r in rows(path) if r.get("settings_hash") == cfg],
             "stop": None, "sent": 0}
    est = Decimal(settings["estimate_per_call"])
    todo = [k for k in plan if k not in done and attempts[k] < ATTEMPTS]

    def record(name, row):
        with _write:
            append(folder / name, row)

    def check_stop():
        if state["stop"]:
            raise Stop(state["stop"])
        if state["streak"] >= 10:
            raise Stop("Ten consecutive failures")
        c = state["costs"]
        if not smoke and len(c) >= 20 and sum(c) > Decimal("1.5") * est * len(c):
            raise Stop("Mean cost exceeds 1.5x the estimate; re-estimate and get approval")

    def one(key):
        it, body, ih = plan[key]
        waits = 0
        while True:
            with _write:
                check_stop()
                if crash_after is not None and state["sent"] >= crash_after:
                    raise SystemExit("simulated crash")
                state["sent"] += 1
            meta = dict(id=key, settings_hash=cfg, item_hash=ih, model=settings["model"], condition=settings["condition"],
                        endpoint=settings["endpoint"], prompt_version=settings["prompt_version"], seed=settings["seed"],
                        parameters={k: body[k] for k in ("max_tokens", "reasoning", "provider") if k in body},
                        python=platform.python_version(), host=platform.platform(), commit=settings["commit"],
                        runner="orrun.py")
            amount = worst_case(settings, it)
            token = reserve(path, cap, key, settings["model"], amount) if not smoke else uuid.uuid4().hex
            meta["reservation"] = token
            record("started.jsonl", dict(id=key, reservation=token, at=now()))
            t0 = time.time()
            try:
                code, data, retry_after = client.post(body)
            except Exception as exc:  # timeout or connection error: may or may not have been billed
                code, data, retry_after = None, {"error": {"message": type(exc).__name__}}, None
            meta["at"] = now()
            meta["seconds"] = round(time.time() - t0, 2)
            if code != 200 or "choices" not in data:
                err = (data or {}).get("error") or {}
                msg = str(err.get("message", ""))[:300]
                raw = (err.get("metadata") or {}).get("raw") if isinstance(err.get("metadata"), dict) else None
                if raw:
                    msg += f" | provider: {str(raw)[:500]}"
                if code in SETUP_ERRORS:
                    release(path, token) if not smoke else None
                    record("released.jsonl", dict(id=key, reservation=token, at=now(), status=code, message=msg))
                    with _write:
                        if code == 402:
                            state["stop"] = ("Out of OpenRouter credits (402). Every stored output is kept; add credits, "
                                             "then rerun the same command and it continues from the next unfinished id")
                        else:
                            state["stop"] = f"Setup or account error {code}: {msg}"
                    raise Stop(state["stop"])
                if code in RETRY_ERRORS and waits < WAIT_LIMIT and code in (429, 529):
                    release(path, token) if not smoke else None
                    record("released.jsonl", dict(id=key, reservation=token, at=now(), status=code, message=msg, waited=True))
                    waits += 1
                    try:
                        delay = min(300.0, float(retry_after)) if retry_after else min(60.0, 5.0 * 2 ** waits)
                    except ValueError:
                        delay = min(60.0, 5.0 * 2 ** waits)
                    SLEEP(delay)
                    continue
                # a service error or a lost connection: billing unknown, so the reserved maximum stays booked
                if not smoke:
                    settle(path, token, key, settings["model"], amount, settings_hash=cfg, estimated=True,
                           reason=f"no usage reported (status {code})")
                record("errors.jsonl", dict(**meta, reason="service", status=code, message=msg))
                with _write:
                    attempts[key] += 1
                    state["streak"] += 1
                    again = attempts[key] < ATTEMPTS
                if again:
                    SLEEP(min(60.0, 5.0 * 2 ** attempts[key]))
                    continue
                return
            usage = data.get("usage") or {}
            served, provider = str(data.get("model", "")), str(data.get("provider", ""))
            ch = data["choices"][0]
            text = (ch.get("message") or {}).get("content") or ""
            finish = ch.get("finish_reason")
            rtok = ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))
            cost = usage.get("cost")
            extra = dict(settings_hash=cfg, served_model=served, provider=provider, generation_id=data.get("id"),
                         usage=usage)
            if cost is None:
                if not smoke:
                    settle(path, token, key, settings["model"], amount, estimated=True, reason="no cost reported", **extra)
                with _write:
                    state["stop"] = "OpenRouter reported no cost; reconcile with the generation id before going on"
                raise Stop(state["stop"])
            if not smoke:
                settle(path, token, key, settings["model"], Decimal(str(cost)), **extra)
            if provider != settings["provider_name"] or not served.startswith(settings["model"].split(":")[0]):
                record("errors.jsonl", dict(**meta, served_model=served, provider=provider, generation_id=data.get("id"), usage=usage, reason="wrong provider or model"))
                with _write:
                    state["stop"] = f"Served by {provider!r} / {served!r}, not the pinned {settings['provider_name']!r}"
                raise Stop(state["stop"])
            meta.update(served_model=served, provider=provider, generation_id=data.get("id"), finish_reason=finish,
                        native_finish_reason=ch.get("native_finish_reason"),
                        usage=dict(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                                   reasoning_tokens=rtok, cost=cost),
                        input_bound=input_bound(it))
            reason = None
            if usage.get("prompt_tokens") and usage["prompt_tokens"] > input_bound(it):
                with _write:
                    state["stop"] = f"{key}: {usage['prompt_tokens']} input tokens above the reservation bound"
            if finish == "length":
                reason = "max_tokens"
            elif not text.strip():
                reason = "empty"
            elif finish not in ("stop", None) and finish != "length":
                reason = f"finish_{finish}"
            if reason is None:
                try:
                    ans = project.check(it, text)
                except ValueError as exc:
                    reason = f"invalid: {exc}"
            if reason:
                record("errors.jsonl", dict(**meta, reason=reason, text=text[:2000]))
                with _write:
                    attempts[key] += 1
                    state["streak"] += 1
                    state["costs"].append(Decimal(str(cost)))
                if attempts[key] < ATTEMPTS and reason != "max_tokens":
                    continue
                return
            ans["nfc"] = unicodedata.is_normalized("NFC", text)
            record("outputs.jsonl", dict(**meta, answer=ans, made_by=f"{served} via OpenRouter ({provider})"))
            with _write:
                state["streak"] = 0
                state["costs"].append(Decimal(str(cost)))
            return

    try:
        _drive(one, todo, workers)
    except Stop as exc:
        record("stops.jsonl", dict(at=now(), reason=str(exc), stored=len(rows(folder / "outputs.jsonl"))))
        raise
    return status(stage, settings, list(plan))


def _drive(one, todo, workers):
    if workers <= 1:
        for k in todo:
            one(k)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(one, k) for k in todo]
            first = None
            for f in futures:
                try:
                    f.result()
                except Stop as exc:
                    first = first or exc
            if first:
                raise first


def status(stage, settings, planned):
    folder = output_folder(stage, settings)
    out = rows(folder / "outputs.jsonl")
    err = rows(folder / "errors.jsonl")
    path = ledger(settings, stage == "smoke")
    spent, held, _, _ = balance(path) if path.exists() else (Decimal(0), Decimal(0), {}, set())
    ids = [r["id"] for r in out]
    return dict(stage=stage, model=settings["model"], condition=settings["condition"], planned=len(planned),
                stored=len(ids), missing=len(set(planned) - set(ids)), duplicates=len(ids) - len(set(ids)),
                errors=dict(Counter(r["reason"] for r in err)), stage2_spent_usd=float(spent), stage2_reserved_usd=float(held),
                reasoning_calls=sum(1 for r in out if (r["usage"].get("reasoning_tokens") or 0) > 0),
                not_nfc=sum(1 for r in out if not r["answer"].get("nfc", True)))


def reconcile(stage, settings):
    """Book every open reservation of this folder at its reserved maximum (billing unknown), so the cap stays safe."""
    folder = output_folder(stage, settings)
    path = ledger(settings, False)
    started = rows(folder / "started.jsonl")
    closed = {r.get("reservation") for r in rows(folder / "outputs.jsonl") + rows(folder / "errors.jsonl") + rows(folder / "released.jsonl")}
    _, _, holds, settled = balance(path)
    n = 0
    for r in started:
        t = r["reservation"]
        if t in closed:
            continue
        if t not in settled:
            settle(path, t, r["id"], settings["model"], holds.get(t, Decimal(0)), estimated=True, reason="reconciled: in flight at stop",
                   settings_hash=digest(settings))
        append(folder / "errors.jsonl", dict(id=r["id"], reservation=t, at=now(), reason="lost in flight", settings_hash=digest(settings)))
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "canary", "pilot", "main", "status", "reconcile"])
    ap.add_argument("--settings", required=True)
    ap.add_argument("--ids")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--max-cost")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--stage", dest="of_stage")
    a = ap.parse_args()
    settings = json.loads(Path(a.settings).read_text())
    reqf = ROOT / "items/requests/stage2" / settings["short"] / f"{settings['condition']}.jsonl"
    items = rows(reqf)
    if a.stage in ("status", "reconcile"):
        st = a.of_stage or "main"
        print(json.dumps(status(st, settings, [i["id"] for i in items]) if a.stage == "status" else {"reconciled": reconcile(st, settings)}, indent=1))
        return
    if a.ids:
        want = [x.strip() for x in Path(a.ids).read_text().split() if x.strip()]
        want = [x for x in want if x.endswith(f"|{settings['short']}|{settings['condition']}")]
        by = {i["id"]: i for i in items}
        missing = [x for x in want if x not in by]
        if missing:
            raise Stop(f"{len(missing)} ids not in {reqf.name}")
        items = [by[x] for x in want]
    if a.stage == "canary":
        items = items[:1]
    if a.stage == "smoke":
        res = run("smoke", settings, items, ScriptedClient(settings, items), Decimal("0.0001"), a.workers)
    else:
        if not a.yes or not a.max_cost:
            raise Stop("A paid stage needs --yes and --max-cost (the author's approved cap)")
        cap = Decimal(a.max_cost)
        if cap <= 0 or cap > Decimal(str(settings["approved_cap"])):
            raise Stop(f"--max-cost must be above 0 and at most approved_cap ({settings['approved_cap']}) in the settings")
        res = run(a.stage, settings, items, HttpClient(), cap, a.workers)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    try:
        main()
    except Stop as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(3)
