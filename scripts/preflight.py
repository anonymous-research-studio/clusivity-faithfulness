#!/usr/bin/env python3
"""Checks before money is spent on a model run. Standard library only.

  check   free: the key is there and works, each model id exists, and the real input-token
          count of sample requests against what the cap assumes. Bills nothing.
  canary  a few cents: one real request per model, checked to end normally (and to parse as
          JSON with --expect-json). Needs --yes and --cap; refuses if it could pass the cap.

Both write into one result file (default preflight.json), which the experiment-runs gate cites:

  python3 -B -I preflight.py check  --provider anthropic --models claude-haiku-5-5 \
      --requests runs/<run>/sample-requests.jsonl --assumed-input-tokens 2200 \
      --env-file .env --out runs/<run>/preflight.json
  python3 -B -I preflight.py canary --provider anthropic --models claude-haiku-5-5 \
      --requests runs/<run>/sample-requests.jsonl --cap 40 --yes \
      --ledger runs/usage.jsonl --input-price 0.10 --output-price 0.50 \
      --env-file .env --out runs/<run>/preflight.json

--requests: JSONL, one request body per line exactly as the run's own code builds it (the
model field is replaced by each --models entry). --ledger: the usage log budget_guard.py
reads; one log for the pilot and the study, so one cap covers both. Prices: US $ per million
tokens, from the provider's pricing page.

Every check is pass, warn or refuse. Refuse only for: no confirmation or no cap (canary), a call
that could pass the cap, and a missing or rejected key or an unknown model. Everything else
warns, for the person paying to decide. Exit 0 all pass, 1 a warning, 2 a refusal or the check
could not run.

The key is read from the environment or --env-file and never printed, logged or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from runlib import Ledger, Stop, price_guard
from budget_guard import BudgetError

KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
           "openrouter": "OPENROUTER_API_KEY", "ollama": None}
# environment variables that would send the run (or its bill) somewhere else
REDIRECTS = {"anthropic": ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"),
             "openai": ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"),
             "openrouter": (), "ollama": ()}
BASE = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com",
        "openrouter": "https://openrouter.ai", "ollama": "http://localhost:11434"}
ANTHROPIC_VERSION = "2023-06-01"     # what the anthropic Python SDK 1.x sends
# fields a generation request takes that a token count does not need
NOT_COUNTED = ("max_tokens", "stream", "metadata", "service_tier", "temperature", "top_p",
               "top_k", "stop_sequences")
MARGIN = 1.15                        # counted tokens must stay this far under the assumption


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# -- key and HTTP ----------------------------------------------------------------------------

def read_key(provider: str, env_file: str | None) -> str | None:
    name = KEY_ENV[provider]
    if name is None:
        return None
    if os.environ.get(name):
        return os.environ[name]
    if env_file and Path(env_file).exists():
        for line in Path(env_file).read_text().split("\n"):
            k, _, v = line.partition("=")
            if k.strip().removeprefix("export ").strip() == name and v.strip():
                return v.strip().strip("'\"")
    return None


def headers(provider: str, key: str | None) -> dict:
    h = {"Content-Type": "application/json"}
    if provider == "anthropic":
        h.update({"x-api-key": key or "", "anthropic-version": ANTHROPIC_VERSION})
    elif provider in ("openai", "openrouter"):
        h["Authorization"] = f"Bearer {key or ''}"
    return h


class HTTPFail(Exception):
    def __init__(self, status, text):
        super().__init__(f"HTTP {status}: {text[:300]}")
        self.status, self.text = status, text


def http(method: str, url: str, hdrs: dict, body: dict | None = None, timeout=60) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise HTTPFail(e.code, e.read().decode("utf-8", "replace")) from None


def account_problem(status: int | None) -> str | None:
    """As in the FPLP harness: errors every further request would hit too."""
    return {401: "key rejected", 403: "no permission for this key",
            402: "out of credit", 404: "model or host not found"}.get(status)


# -- checks ----------------------------------------------------------------------------------

class Result:
    def __init__(self):
        self.checks = []

    def add(self, name, status, detail, model=None):
        self.checks.append({"name": name, "model": model, "status": status, "detail": detail})

    @property
    def verdict(self) -> str:
        s = {c["status"] for c in self.checks}
        return "refuse" if "refuse" in s else "warn" if "warn" in s else "pass"


def load_requests(path: str) -> list[dict]:
    out = []
    for i, line in enumerate(Path(path).read_text().split("\n"), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                raise SystemExit(f"{path}:{i} is not JSON") from None
    if not out:
        raise SystemExit(f"{path} holds no requests")
    return out


def model_exists(provider, model, key, res: Result) -> bool:
    base = BASE[provider]
    try:
        if provider in ("anthropic", "openai"):
            http("GET", f"{base}/v1/models/{model}", headers(provider, key), timeout=30)
        elif provider == "openrouter":
            ids = {m.get("id") for m in http("GET", f"{base}/api/v1/models",
                                              headers(provider, key))["data"]}
            if model not in ids:
                res.add("model exists", "refuse", "not in OpenRouter's model list", model)
                return False
        else:
            tags = {m.get("name") for m in http("GET", f"{base}/api/tags", {})["models"]}
            if model not in tags and f"{model}:latest" not in tags:
                res.add("model exists", "refuse", "not pulled in the local Ollama", model)
                return False
            show = http("POST", f"{base}/api/show", {}, {"model": model})
            res.add("model exists", "pass", f"local; digest {show.get('digest') or 'n/a'}",
                    model)
            return True
    except HTTPFail as e:
        res.add("model exists", "refuse", account_problem(e.status) or str(e), model)
        return False
    except (urllib.error.URLError, TimeoutError, KeyError) as e:
        res.add("model exists", "refuse", f"could not reach the service: {e}", model)
        return False
    res.add("model exists", "pass", "the key works and the model id is known", model)
    return True


def openrouter_limit(key, cap, res: Result) -> None:
    try:
        d = http("GET", f"{BASE['openrouter']}/api/v1/key", headers("openrouter", key))["data"]
    except HTTPFail as e:
        res.add("key works", "refuse", account_problem(e.status) or str(e))
        return
    left = d.get("limit_remaining")
    if left is None:
        res.add("key spending limit", "warn", "the key has no spending limit of its own; set "
                "one on openrouter.ai so the account cannot be charged past the cap")
    elif cap is not None and left < cap:
        res.add("key spending limit", "warn", f"the key has ${left:.2f} left, below the "
                f"${cap:.2f} cap")
    else:
        res.add("key spending limit", "pass", f"${left:.2f} left on the key")


def count_tokens(provider, model, key, bodies, assumed, res: Result) -> None:
    if provider == "ollama":
        res.add("input tokens", "pass", "local model: tokens cost time, not money", model)
        return
    counts, rough = [], provider != "anthropic"
    for body in bodies:
        b = {**body, "model": model}
        if rough:          # no free counting endpoint used here: characters / 4
            counts.append(len(json.dumps(b.get("messages") or b.get("input") or b)) // 4)
            continue
        b = {k: v for k, v in b.items() if k not in NOT_COUNTED}
        try:
            counts.append(http("POST", f"{BASE['anthropic']}/v1/messages/count_tokens",
                               headers("anthropic", key), b)["input_tokens"])
        except HTTPFail as e:
            res.add("input tokens", "warn", f"the count was refused ({e}); the same request "
                    "may be refused when sent", model)
            return
    top, mean = max(counts), round(sum(counts) / len(counts), 1)
    how = "rough (characters / 4)" if rough else "counted by the API"
    detail = f"{how}: mean {mean}, max {top} on {len(counts)} requests"
    if assumed is None:
        res.add("input tokens", "warn", detail + "; no --assumed-input-tokens to compare", model)
    elif top * MARGIN > assumed:
        res.add("input tokens", "warn", detail + f"; above what the cap assumes ({assumed}) "
                f"with a {MARGIN:g}x margin: raise the assumption first", model)
    else:
        res.add("input tokens", "pass" if not rough else "warn",
                detail + f"; within the assumed {assumed}", model)
    res.checks[-1]["counts"] = {"mean": mean, "max": top, "n": len(counts), "rough": rough}


def check(args, res: Result) -> None:
    key = read_key(args.provider, args.env_file)
    if KEY_ENV[args.provider] and not key:
        res.add("key present", "refuse", f"no {KEY_ENV[args.provider]} in the environment "
                "or the env file; nothing was sent")
        return
    if KEY_ENV[args.provider]:
        res.add("key present", "pass", f"{KEY_ENV[args.provider]} found (not shown)")
    for var in REDIRECTS[args.provider]:
        if os.environ.get(var):
            res.add("no redirect", "warn", f"{var} is set: calls or billing may go elsewhere")
    if args.provider == "openrouter":
        openrouter_limit(key, args.cap, res)
    bodies = load_requests(args.requests)
    for model in args.models:
        if model_exists(args.provider, model, key, res):
            count_tokens(args.provider, model, key, bodies, args.assumed_input_tokens, res)
            counts = res.checks[-1].get("counts", {})
            bound = max(args.assumed_input_tokens or 0, counts.get("max", 0))
            if bound:
                try:
                    price = json.loads(Path(args.prices).read_text())[model] if args.prices else {}
                    price_guard(model, bound, price)
                except (Stop, KeyError) as exc:
                    res.add("price tier", "warn", str(exc), model)


# -- canary ----------------------------------------------------------------------------------

def spent(ledger: Path, pin: float, pout: float) -> float:
    """What the usage log already holds, as budget_guard.py counts it (input/output tokens or a
    reported cost_usd per line)."""
    if not ledger.exists():
        return 0.0
    total = 0.0
    for line in ledger.read_text().split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        if "cost_usd" in r:
            total += float(r["cost_usd"])
            continue
        u = r.get("usage", r)
        if u.get("cache_creation_input_tokens") or u.get("cache_read_input_tokens"):
            raise SystemExit("the ledger has cache tokens: count it with budget_guard.py and "
                             "its cache prices")
        tin = u.get("input_tokens", u.get("prompt_tokens", 0)) or 0
        tout = u.get("output_tokens", u.get("completion_tokens", 0)) or 0
        total += (tin * pin + tout * pout) / 1e6
    return total


def send(provider, key, body) -> tuple[str | None, str, dict, str | None]:
    """(text, how it ended, usage) for one request."""
    if provider == "anthropic":
        r = http("POST", f"{BASE['anthropic']}/v1/messages", headers(provider, key), body, 600)
        text = next((b.get("text") for b in r.get("content", []) if b.get("type") == "text"),
                    None)
        return text, r.get("stop_reason") or "?", r.get("usage", {}), r.get("model")
    if provider == "ollama":
        r = http("POST", f"{BASE['ollama']}/api/chat", {}, {**body, "stream": False}, 600)
        return (r.get("message", {}).get("content"), r.get("done_reason") or "?",
                {"input_tokens": r.get("prompt_eval_count", 0),
                 "output_tokens": r.get("eval_count", 0)}, r.get("model"))
    base = BASE[provider] + ("/api/v1" if provider == "openrouter" else "/v1")
    if "input" in body and "messages" not in body:          # OpenAI Responses API
        r = http("POST", f"{base}/responses", headers(provider, key), body, 600)
        text = r.get("output_text") or next(
            (c.get("text") for o in r.get("output", []) for c in o.get("content", []) or []
             if c.get("type") == "output_text"), None)
        u = r.get("usage", {})
        return text, r.get("status") or "?", {"input_tokens": u["input_tokens"],
                                              "output_tokens": u["output_tokens"]}, r.get("model")
    r = http("POST", f"{base}/chat/completions", headers(provider, key), body, 600)
    ch = (r.get("choices") or [{}])[0]
    return ch.get("message", {}).get("content"), ch.get("finish_reason") or "?", r.get("usage", {}), r.get("model")


NORMAL = {"end_turn", "stop", "completed"}


def canary(args, res: Result) -> None:
    if not args.yes or args.cap is None:
        res.add("confirmation", "refuse", "a paid request needs --cap and --yes, given only "
                "after the person paying approved the run and its cap; nothing was sent")
        return
    key = read_key(args.provider, args.env_file)
    if KEY_ENV[args.provider] and not key:
        res.add("key present", "refuse", f"no {KEY_ENV[args.provider]}; nothing was sent")
        return
    paid = args.provider != "ollama"
    if len(set(args.models)) != len(args.models):
        res.add("models", "refuse", "duplicate canary model id")
        return
    if paid and (not args.ledger or (not args.prices and (args.input_price is None or args.output_price is None or len(args.models) != 1))):
        res.add("cap", "refuse", "a paid canary needs --input-price, --output-price and "
                "--ledger to keep to the cap; nothing was sent")
        return
    ledger = Path(args.ledger) if args.ledger else None
    body0 = load_requests(args.requests)[0]
    for model in args.models:
        body = {**body0, "model": model}
        if paid:
            try:
                price = (json.loads(Path(args.prices).read_text())[model] if args.prices else
                         {"input": args.input_price, "output": args.output_price})
                worst_in = args.assumed_input_tokens
                price_guard(model, worst_in, price)
                if body.get("n", 1) != 1 or body.get("service_tier") not in (None, "default"):
                    raise Stop("Canary prices one standard-tier completion per request")
                if any(t.get("type", "custom") not in {"custom","function"} for t in body.get("tools", [])):
                    raise Stop("Canary supports token-priced tools only")
                maximum = next((body[k] for k in ("max_tokens", "max_completion_tokens",
                               "max_output_tokens") if k in body), None)
                if '"cache_control"' in json.dumps(body):
                    raise Stop("Use the study runner for explicitly cached requests")
                budget = Ledger(ledger, args.cap, price)
                token = budget.reserve(f"canary-{model}", model, worst_in, maximum)
            except (KeyError, Stop, BudgetError, ValueError) as exc:
                res.add("cap", "refuse", str(exc), model)
                return
        try:
            text, ended, usage, served = send(args.provider, key, body)
        except HTTPFail as e:
            if paid and e.status in (400,401,402,403,404,413,422,429):
                budget.release(token)
            fatal = account_problem(e.status) or ("out of credit" if "credit balance" in e.text.lower() else None)
            res.add("canary", "refuse" if fatal else "warn",
                    fatal or f"request rejected (HTTP {e.status})", model)
            return
        except (urllib.error.URLError, TimeoutError):
            res.add("canary", "warn", "no reply; billing uncertain, reservation retained", model)
            return
        if paid:
            try:
                budget.settle(token, f"canary-{model}", model, usage, at=now(), served_model=served)
            except Stop as exc:
                res.add("billing", "refuse", str(exc), model)
                return
        if served and served != model:
            res.add("served model", "refuse", f"received {served}", model)
            return
        problems = []
        if ended not in NORMAL:
            problems.append(f"ended with '{ended}' (cut off, refused or failed)")
        if text is None:
            problems.append("no text in the reply")
        elif args.expect_json:
            try:
                json.loads(text)
            except json.JSONDecodeError:
                problems.append("the reply is not JSON")
        res.add("canary", "warn" if problems else "pass",
                "; ".join(problems) or f"ended '{ended}'", model)
        res.checks[-1]["usage"] = usage


# -- main ------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "canary"])
    ap.add_argument("--provider", required=True, choices=list(KEY_ENV))
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--assumed-input-tokens", type=int)
    ap.add_argument("--env-file")
    ap.add_argument("--cap", type=float)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--ledger")
    ap.add_argument("--prices", help="JSON file keyed by model: input, output USD/M and optional max_input_tokens")
    ap.add_argument("--input-price", type=float)
    ap.add_argument("--output-price", type=float)
    ap.add_argument("--expect-json", action="store_true")
    ap.add_argument("--out", default="preflight.json")
    args = ap.parse_args(argv)

    res = Result()
    out = Path(args.out)
    doc = json.loads(out.read_text()) if out.exists() else {"tool": "experiment-runs"}
    sample_hash = hashlib.sha256(Path(args.requests).read_bytes()).hexdigest()
    previous = doc.get("check", {})
    if args.cmd == "canary" and previous and (
        previous["verdict"] == "refuse" or previous["provider"] != args.provider
        or previous["models"] != args.models or previous["requests_sha256"] != sample_hash
    ):
        res.add("free check", "refuse", "rerun the free check on the current sample and models")
    elif args.cmd == "canary" and any(
        c.get("counts", {}).get("max", 0) * MARGIN > (args.assumed_input_tokens or 0)
        for c in previous.get("checks", [])
    ):
        res.add("cap", "refuse", "the input reservation is below the free check's measured bound")
    else:
        (check if args.cmd == "check" else canary)(args, res)
    doc[args.cmd] = {"at": now(), "provider": args.provider, "models": args.models,
                     "requests_sha256": sample_hash, "cap_usd": args.cap, "verdict": res.verdict,
                     "checks": res.checks}
    doc["verdict"] = max((doc[k]["verdict"] for k in ("check", "canary") if k in doc),
                         key=["pass", "warn", "refuse"].index)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    for c in res.checks:
        print(f"{c['status'].upper():7} {c['name']}{' (' + c['model'] + ')' if c['model'] else ''}"
              f": {c['detail']}")
    print(f"{args.cmd}: {res.verdict} -> {out}")
    return {"pass": 0, "warn": 1, "refuse": 2}[res.verdict]


if __name__ == "__main__":
    sys.exit(main())
