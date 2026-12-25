"""Message Batches runner (50% price) with the same records, ledger and guards as runlib.py.

Added Dec 10, 2026 for the clusivity main stage; revised the same day after an independent review (v2).
Same request bodies as the synchronous runner (project.py build()), same output record format, same study-wide
ledger and hard cap. What is new, and how it is guarded:

  Hard cap      Every request is reserved in the shared ledger at its worst case before its batch is created:
                input bound = UTF-8 bytes of the whole request body except max_tokens, + 200 (each token covers at
                least one byte); output = max_tokens. A folder's first batch (the probe, at most 25 requests) is
                reserved at the STANDARD price; later batches at the batch price, once the probe has shown batch
                billing. A batch holds only the requests that fit under the cap; the rest wait for a later round.
  Batch price   Settled at settings["batch_price"]. A result reporting any service tier other than "batch"
                (including none) is settled at the standard price and blocks the folder (blocked.jsonl).
  No double     One study-wide submit lock covers writing the intent (ids, custom ids, reservations, then the
  sending       holds), creating the batch (with a 120 s timeout) and recording its id. Nothing is submitted while
                any intent in the study is unresolved. If a run stops between intent and recorded id, the next run
                (any folder) lists the workspace's batches: exactly one unknown batch with the same request count,
                created within [intent - 30 min, intent + 60 min], is adopted; none, once 15 minutes have passed
                since the intent or the failed create, voids the intent (holds released, ids resent); more stops.
                An adopted batch must return exactly the intent's custom ids. Every start also stops if an unknown
                batch matches a voided intent's window (a batch that existed after all).
  Resume        Collection is idempotent per reservation: a result already settled is not settled again, a result
                already written is not written again. Kill it at any point and rerun the same command.
  Blocks        Wrong tier, input over the bound, an unexpected error type, or a wrong served model is written to
                blocked.jsonl (or the ledger's billing review) the moment it is seen, so a crash cannot lose it.
  Attempts      Invalid replies, refusals, max_tokens and empty replies use one of the item's attempts (3; canary
                1), as in runlib. Expired, canceled, api_error and overloaded_error are unbilled and resent; an id
                left unsent 3 times stops the run. Any other error type blocks the folder.
  Cancel        `cancel` cancels this folder's open batches and marks the folder; the run collects what finished,
                then stops without resending; `uncancel` clears the mark.
  Drift stop    After 20 settled results, a mean cost above 1.5x estimate_per_call stops before the next batch
                (each folder's probe batch is settled first, so this fires before any large batch).
  Smoke         The smoke stage uses its own registry (smoke-batches.jsonl) and ledger, never the real ones.
  Ten failures  Ten consecutive failed results stop the run.
  Polling       Transient errors while polling (429, 5xx, connection) are retried; 30 in a row stop the run.

usage:
  batchrun.py {smoke,canary,pilot,main} --study S --settings F --items I --project P [--max-cost C --yes]
  batchrun.py status --study S --settings F --items I [--report-stage main]
  batchrun.py {cancel,uncancel} --study S --settings F --report-stage main
  batchrun.py resolve-orphan --study S --settings F --batch-id ID   (after checking the batch in the Console)
"""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from importlib.metadata import version, PackageNotFoundError
import hashlib
import json
import platform
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib as R  # noqa: E402
from runlib import Stop, append, digest, lock, rows  # noqa: E402

POLL = 60
MAX_CHUNK = 1000
PROBE_CHUNK = 25
UNSENT_LIMIT = 3
POLL_ERRORS = 30
CREATE_TIMEOUT = 120.0
CLOCK_SKEW = timedelta(minutes=30)   # tolerated difference between this machine's clock and the API's
ADOPT_WINDOW = timedelta(minutes=60)  # a batch created later than this after its intent is not ours
SETTLE_TIME = timedelta(minutes=15)   # an intent (or failed create) younger than this is not declared void
FAIL_ON = (400, 401, 402, 403, 404, 413, 422)
TRANSIENT = (408, 409, 429, 500, 502, 503, 504, 529)
RESEND_ERRORS = ("api_error", "overloaded_error")
CID = re.compile(r"[a-zA-Z0-9_-]{1,64}")


def now():
    return datetime.now(timezone.utc)


def custom_id(item_id):
    return "c" + hashlib.sha256(item_id.encode()).hexdigest()[:40]


def input_bound(body):
    rest = {k: v for k, v in body.items() if k != "max_tokens"}
    return len(json.dumps(rest, ensure_ascii=False, sort_keys=True).encode("utf-8")) + 200


def transient(exc):
    """Retry while polling only network failures and the listed HTTP codes; anything else is a real error."""
    code = getattr(exc, "status_code", None)
    if code is not None:
        return code in TRANSIENT
    return any(c.__name__ in ("APIConnectionError", "APITimeoutError", "TransportError")  # TransportError: httpx,
               for c in type(exc).__mro__)                                                # raised mid-stream


def unpack(obj):
    return obj.model_dump() if hasattr(obj, "model_dump") else dict(obj)


def as_dt(v):
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(str(v).replace("Z", "+00:00"))


class Registry:
    """Study-wide record of batch intents and batches (all models, stages and folders). Reads and writes lock."""

    def __init__(self, study, smoke=False):
        name = "smoke-batches" if smoke else "batches"  # smoke runs (fake service) never touch the real registry
        self.path = Path(study) / f"{name}.jsonl"
        self.lockfile = Path(study) / f"{name}.jsonl.lock"
        self.submit_lock = Path(study) / f"{name}.submit.lock"

    def add(self, **row):
        with lock(self.lockfile):
            append(self.path, dict(at=now().isoformat(), **row))

    def state(self):
        with lock(self.lockfile):
            log = rows(self.path)
        s = NS(intents={}, outcome={}, collected=set(), known=set(), failed={}, voided=[], cancelled=set(),
               resolved=set())
        for r in log:
            e = r["event"]
            if e == "intent":
                s.intents[r["intent"]] = r
            elif e in ("submitted", "adopted"):
                s.outcome[r["intent"]] = r["batch_id"]
                s.known.add(r["batch_id"])
            elif e == "void":
                s.outcome[r["intent"]] = None
                if r.get("reason", "").startswith("no batch"):
                    s.voided.append(r["intent"])
            elif e == "create_failed":
                s.failed[r["intent"]] = as_dt(r["at"])
            elif e == "collected":
                s.collected.add(r["intent"])
            elif e == "cancel_requested":
                s.cancelled.add(r["folder"])
            elif e == "cancel_cleared":
                s.cancelled.discard(r["folder"])
            elif e == "orphan_resolved":
                s.resolved.add(r["batch_id"])
        s.unresolved = [s.intents[i] for i in s.intents if i not in s.outcome]
        return s


def execute(study, settings, items, build, check, *, stage, yes=False, cap=None, client=None,
            poll=POLL, max_chunk=MAX_CHUNK, simulate=None, sleep=None):
    if stage not in {"smoke", "canary", "pilot", "main"}:
        raise Stop("Unknown stage")
    smoke = stage == "smoke"
    items = list(items)
    if stage == "canary" and len(items) != 1:
        raise Stop("Select one canary item per model")
    if not smoke and (not yes or cap is None or R.to_decimal(cap, "cap") <= 0
                      or R.to_decimal(cap, "cap") > R.to_decimal(settings["approved_cap"], "approved cap")):
        raise Stop("A paid stage needs approval and its named cap")
    if "batch_price" not in settings:
        raise Stop("settings need batch_price (from the provider's pricing page, with source and date)")
    study = Path(study).resolve()
    folder = R.output_folder(study, stage, settings)
    with lock(folder / ".run.lock"):
        try:
            return _Run(study, folder, settings, items, build, check, smoke, cap,
                        client if client is not None else (FakeClient(items) if smoke else None),
                        poll, max_chunk, simulate, sleep or R.SLEEP, 1 if stage == "canary" else 3).run()
        except Stop as exc:
            append(folder / "stops.jsonl", dict(at=now().isoformat(), reason=str(exc)))
            raise


class _Run:
    def __init__(self, study, folder, settings, items, build, check, smoke, cap, client, poll,
                 max_chunk, simulate, sleep, attempt_limit):
        self.study, self.folder, self.settings, self.check = study, folder, settings, check
        self.smoke, self.client, self.poll, self.max_chunk = smoke, client, poll, max_chunk
        self.simulate, self.sleep, self.limit = simulate or {}, sleep, attempt_limit
        self.model = settings["model"]
        self.config_hash = digest(settings)
        self.key = folder.relative_to(study).as_posix()  # folder identity, independent of where the study lives
        self.registry = Registry(study, smoke)
        ledger_path = study / ("smoke-usage.jsonl" if smoke else "usage.jsonl")
        self.ledger = R.Ledger(ledger_path, "1000000" if smoke else cap, settings["batch_price"])
        self.standard = R.Ledger(ledger_path, "1000000" if smoke else cap, settings["price"])
        self.estimate = R.to_decimal(settings["estimate_per_call"], "estimate")
        self.poll_errors, self.waits, self.saved = Counter(), 0, 0
        self.cancel_sent = set()
        self.plan = {}
        cids = {}
        for item in items:
            key = item["id"]
            if not isinstance(key, str) or not key or key in self.plan:
                raise Stop("Expected unique nonempty string item ids")
            body = build(item)
            if body["model"] != self.model:
                raise Stop("Builder changed the configured model")
            if any(k in body for k in ("extra_headers", "extra_body", "extra_query", "service_tier", "stream")) \
                    or any(t.get("type", "custom") != "custom" for t in body.get("tools", [])) \
                    or '"cache_control"' in json.dumps(body):
                raise Stop("This runner prices plain batch Messages token usage only")
            cid = custom_id(key)
            if cid in cids:
                raise Stop(f"custom_id collision: {key} and {cids[cid]}")
            cids[cid] = key
            bound = input_bound(body)
            R.price_guard(self.model, bound, settings["price"])
            self.plan[key] = (item, body, digest([item, body]), cid, bound)

    # ---------- records ----------
    def prepare(self):
        # "runner" makes runlib.py refuse this folder (its manifest has no such key) and this runner refuse runlib's.
        manifest = {"settings_hash": self.config_hash, "items": {k: v[2] for k, v in self.plan.items()},
                    "runner": "batch"}
        existing = rows(self.folder / "manifest.jsonl")
        if existing and existing != [manifest]:
            if existing[0].get("runner") != "batch":
                raise Stop("This folder holds the synchronous runner's records; use a new settings revision")
            raise Stop("Settings or items changed; choose a new output directory and retain the study ledger")
        if (self.folder / "started.jsonl").exists():
            raise Stop("This folder holds the synchronous runner's in-flight records; use a new settings revision")
        if not existing:
            if any((self.folder / f).exists() for f in ("outputs.jsonl", "errors.jsonl")):
                raise Stop("Existing rows have no manifest")
            append(self.folder / "manifest.jsonl", manifest)
        for row in rows(self.folder / "outputs.jsonl") + rows(self.folder / "errors.jsonl"):
            if row.get("settings_hash") != self.config_hash or row.get("item_hash") != manifest["items"].get(row["id"]):
                raise Stop("Existing records do not match the frozen settings and item hashes")

    def records(self):
        return (rows(self.folder / "outputs.jsonl"), rows(self.folder / "errors.jsonl"),
                rows(self.folder / "unsent.jsonl"))

    def ledger_rows(self):
        with lock(self.ledger.lockfile):
            return rows(self.ledger.path)

    def block(self, reason, **extra):
        append(self.folder / "blocked.jsonl", dict(at=now().isoformat(), reason=reason, **extra))

    def check_blocked(self):
        b = rows(self.folder / "blocked.jsonl")
        if b:
            raise Stop(f"Folder blocked ({len(b)}): {b[-1]['reason']}. Resolve it, then move blocked.jsonl aside")

    def mine(self, intent):
        return intent.get("folder") == self.key

    def open_batches(self, s=None):
        s = s or self.registry.state()
        return [(i, s.outcome[i]) for i in s.intents
                if self.mine(s.intents[i]) and s.outcome.get(i) and i not in s.collected]

    def get_client(self):
        if self.client is None:
            self.client = R.sdk_client()
        return self.client

    # ---------- guards ----------
    def check_stop(self):
        outputs, errors, _ = self.records()
        streak = 0
        for row in sorted(outputs + errors, key=lambda r: r["at"]):
            streak = streak + 1 if "reason" in row else 0
        if streak >= 10:
            raise Stop("Ten consecutive failures")
        prior = [Decimal(str(r["cost_usd"])) for r in self.ledger_rows()
                 if r.get("model") == self.model and r.get("settings_hash") == self.config_hash]
        if len(prior) >= 20 and sum(prior) > Decimal("1.5") * self.estimate * len(prior):
            raise Stop("Mean cost exceeds 1.5x estimate; re-estimate and obtain approval")

    def recent_batches(self, since):
        """Workspace batches created at or after `since` (newest first)."""
        out = []
        for b in self.get_client().messages.batches.list(limit=100):
            if as_dt(b.created_at) < since:
                break
            out.append(b)
        return out

    def orphan_check(self):
        """Stop if a batch the registry does not know matches a voided intent's window (it existed after all)."""
        s = self.registry.state()
        voided = [s.intents[i] for i in s.voided if i in s.intents]
        if not voided:
            return
        earliest = min(as_dt(v["at"]) for v in voided) - CLOCK_SKEW
        for b in self.recent_batches(earliest):
            if b.id in s.known or b.id in s.resolved:
                continue
            n = sum(unpack(b.request_counts).values())
            for v in voided:
                at = as_dt(v["at"])
                if n == len(v["requests"]) and at - CLOCK_SKEW <= as_dt(b.created_at) <= at + ADOPT_WINDOW:
                    raise Stop(f"Unknown batch {b.id} matches voided intent {v['intent']}; it may have been "
                               "created after all. Check it in the Console; if it is not this study's, run "
                               f"`batchrun.py resolve-orphan --batch-id {b.id}`")

    # ---------- reconcile (caller holds the submit lock) ----------
    def reconcile(self):
        s = self.registry.state()
        if len(s.unresolved) > 1:
            raise Stop(f"{len(s.unresolved)} unresolved batch intents in the study; reconcile by hand")
        for intent in s.unresolved:
            at = as_dt(intent["at"])
            cands = [b.id for b in self.recent_batches(at - CLOCK_SKEW)
                     if b.id not in s.known and sum(unpack(b.request_counts).values()) == len(intent["requests"])
                     and as_dt(b.created_at) <= at + ADOPT_WINDOW]
            if len(cands) == 1:
                self.registry.add(event="adopted", intent=intent["intent"], batch_id=cands[0],
                                  folder=intent["folder"])
            elif len(cands) > 1:
                raise Stop(f"Several unknown batches could belong to intent {intent['intent']}: {cands}; "
                           "check them in the Console before rerunning")
            elif now() - max(at, s.failed.get(intent["intent"], at)) >= SETTLE_TIME:
                for r in intent["requests"]:
                    self.ledger.release(r["reservation"])
                self.registry.add(event="void", intent=intent["intent"], folder=intent["folder"],
                                  reason="no batch was created for this intent")
            # else: too soon to conclude the batch does not exist; the run loop waits and looks again

    # ---------- submit (caller holds the submit lock) ----------
    def pending(self, s):
        outputs, errors, unsent = self.records()
        done = {r["id"] for r in outputs}
        attempts = Counter(r["id"] for r in errors)
        unsent_n = Counter(r["id"] for r in unsent if r.get("outcome") != "canceled")
        in_flight = set()
        for i, it in s.intents.items():
            if self.mine(it) and (i not in s.outcome or (s.outcome[i] and i not in s.collected)):
                in_flight |= {r["id"] for r in it["requests"]}
        for key, n in unsent_n.items():
            if n >= UNSENT_LIMIT and key not in done:
                raise Stop(f"{key} was left unsent {n} times (expired or server error)")
        return [k for k in self.plan if k not in done and k not in in_flight and attempts[k] < self.limit]

    def probing(self):
        s = self.registry.state()
        mine = {s.outcome[i] for i in s.intents if self.mine(s.intents[i]) and s.outcome.get(i)}
        return not any(r.get("batch_id") in mine and (r.get("usage") or {}).get("service_tier") == "batch"
                       for r in self.ledger_rows())

    def submit(self, keys):
        probe = self.probing()
        keys = keys[: min(self.max_chunk, PROBE_CHUNK) if probe else self.max_chunk]
        L = self.ledger
        g = (self.standard if probe else self.ledger).guard
        rate = max(v for v in (g.input_price, g.cache_write_price, g.cache_read_price) if v is not None)
        intent, reqs, amounts = uuid.uuid4().hex, [], []
        with lock(L.lockfile):
            spent, pending = L.balance()
            blocked = rows(L.path.with_suffix(".billing-review.jsonl"))
            settled = {r.get("reservation") for r in rows(L.path)}
            if any(r["reservation"] not in settled for r in blocked):
                raise Stop("Resolve the outstanding provider charge in the billing review")
            for key in keys:
                _, body, item_hash, cid, bound = self.plan[key]
                if type(body["max_tokens"]) is not int or body["max_tokens"] <= 0:
                    raise Stop("Set an explicit positive output limit on the wire request")
                amount = (bound * rate + body["max_tokens"] * g.output_price) / 1_000_000
                if spent + pending + amount > L.guard.cap or spent + pending >= L.guard.cap:
                    if not reqs:
                        raise Stop(f"Cap {L.guard.cap}, spent {spent}, reserved {pending}, next {amount}")
                    break
                pending += amount
                reqs.append(dict(id=key, custom_id=cid, reservation=uuid.uuid4().hex, item_hash=item_hash))
                amounts.append(amount)
            # The intent goes first: holds without an intent could never be released.
            self.registry.add(event="intent", intent=intent, folder=self.key, model=self.model,
                              settings_hash=self.config_hash, probe=probe, requests=reqs)
            for r, amount in zip(reqs, amounts):
                append(L.holds, dict(reservation=r["reservation"], held=str(amount), id=r["id"], model=self.model))
        if self.simulate.get("crash") == "after_intent":
            raise Stop("Simulated interruption after the intent, before the batch was created")
        try:
            batch = self.get_client().messages.batches.create(
                requests=[{"custom_id": r["custom_id"], "params": self.plan[r["id"]][1]} for r in reqs],
                timeout=CREATE_TIMEOUT)
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            if code in FAIL_ON or code in (429, 529) or "credit balance" in str(exc).lower():
                for r in reqs:
                    self.ledger.release(r["reservation"])
                self.registry.add(event="void", intent=intent, folder=self.key, reason=f"create failed ({code})")
                if code in (429, 529):
                    self.waits += 1
                    if self.waits > R.WAIT_LIMIT:
                        raise Stop(f"Batch creation rate-limited {self.waits} times") from None
                    self.sleep(R.wait_seconds(exc, self.waits))
                    return
                raise Stop(f"Batch rejected ({code}): {str(exc)[:200]}") from None
            self.registry.add(event="create_failed", intent=intent, folder=self.key, code=code,
                              error=type(exc).__name__)
            raise Stop(f"Batch creation uncertain ({code or type(exc).__name__}); rerun to reconcile") from None
        if batch.id in self.registry.state().known:
            raise Stop(f"The API returned a batch id already recorded ({batch.id}); reconcile by hand")
        if self.simulate.get("crash") == "after_create":
            raise Stop("Simulated interruption after the batch was created, before its id was recorded")
        self.registry.add(event="submitted", intent=intent, batch_id=batch.id, folder=self.key,
                          requests=len(reqs))

    # ---------- collect ----------
    def poll_call(self, batch_id, fn):
        """Errors are counted per batch until it is collected, so alternating failures still add up."""
        try:
            return fn(batch_id), True
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                raise Stop(f"Batch {batch_id} not found or its results unavailable (404); check the Console") from None
            if not transient(exc):
                raise
            self.poll_errors[batch_id] += 1
            if self.poll_errors[batch_id] >= POLL_ERRORS:
                raise Stop(f"{self.poll_errors[batch_id]} polling errors on batch {batch_id} "
                           f"({type(exc).__name__})") from None
            return None, False

    def collect(self, intent_id, batch_id):
        s = self.registry.state()
        intent = s.intents[intent_id]
        client = self.get_client()
        b, ok = self.poll_call(batch_id, client.messages.batches.retrieve)
        if ok and b.processing_status != "ended" and self.key in s.cancelled and batch_id not in self.cancel_sent:
            try:
                client.messages.batches.cancel(batch_id)  # the folder is cancelled: stop this batch too
            except Exception as exc:  # e.g. it ended meanwhile; collection below handles either case
                print(f"cancel of {batch_id} failed: {type(exc).__name__}")
            self.cancel_sent.add(batch_id)
        if not ok or b.processing_status != "ended":
            return False
        results, ok = self.poll_call(batch_id, lambda bid: list(client.messages.batches.results(bid)))
        if not ok:
            return False
        want = {r["custom_id"]: r for r in intent["requests"]}
        settled = {r.get("reservation") for r in self.ledger_rows()}
        outputs, errors, unsent = self.records()
        closed = {r.get("reservation") for r in outputs + errors + unsent}
        done = {r["id"] for r in outputs}
        seen = set()
        sdk = None
        if not self.smoke:
            try:
                sdk = version("anthropic")
            except PackageNotFoundError:
                sdk = None
        for res in results:
            cid = res.custom_id
            if cid not in want or cid in seen:
                self.block(f"batch {batch_id} returned an unexpected or repeated custom_id {cid}")
                raise Stop(f"Batch {batch_id} returned an unexpected or repeated custom_id {cid}; reconcile by hand")
            seen.add(cid)
            req = want[cid]
            key, token = req["id"], req["reservation"]
            item, body, item_hash, _, bound = self.plan[key]
            kind = res.result.type
            usage = tier = served = None
            if kind == "succeeded":
                msg = res.result.message
                usage = unpack(msg.usage)
                served, ended, tier = msg.model, msg.stop_reason, usage.get("service_tier")
                # Checked on every pass, before the resume skip, so a crash cannot lose them.
                if tier != "batch":
                    self.block(f"{key} billed at service tier {tier!r}, not batch", batch_id=batch_id)
                if usage.get("input_tokens", 0) > bound:
                    self.block(f"{key}: {usage['input_tokens']} input tokens exceed the reserved bound {bound}",
                               batch_id=batch_id)
            if kind == "errored":
                err = getattr(getattr(getattr(res.result, "error", None), "error", None), "type", None)
                if err not in RESEND_ERRORS:
                    self.block(f"{key}: batch error {err}", batch_id=batch_id)
            if token in closed:
                continue
            if key in done and kind == "succeeded":
                self.block(f"{key} already has an output; batch {batch_id} answered it again", batch_id=batch_id)
                continue
            meta = dict(id=key, settings_hash=self.config_hash, item_hash=item_hash, at=now().isoformat(),
                        model=self.model, seed=self.settings["seed"], prompt_version=self.settings["prompt_version"],
                        parameters={k: body[k] for k in ("max_tokens", "temperature", "top_p", "top_k", "thinking",
                                                         "output_config") if k in body},
                        python=platform.python_version(), host=platform.platform(), commit=self.settings["commit"],
                        sdk=sdk, reservation=token, batch_id=batch_id, custom_id=cid, runner="batch")
            if kind != "succeeded":
                self.ledger.release(token)
                err = getattr(getattr(getattr(res.result, "error", None), "error", None), "type", None)
                if kind == "errored" and err not in RESEND_ERRORS:
                    append(self.folder / "errors.jsonl", dict(meta, reason=f"batch error ({err})"))
                else:
                    append(self.folder / "unsent.jsonl", dict(meta, outcome=kind, error_type=err))
                continue
            meta.update(request_id=msg.id, served_model=served, stop_reason=ended, service_tier=tier)
            if token not in settled:
                try:
                    if tier == "batch":
                        self.ledger.settle(token, key, self.model, usage, settings_hash=self.config_hash,
                                           served_model=served, at=meta["at"], batch_id=batch_id)
                    else:
                        std = self.standard.guard.cost_of(usage.get("input_tokens", 0), usage.get("output_tokens", 0))
                        self.standard.settle(token, key, self.model, dict(usage, cost=float(std)),
                                           settings_hash=self.config_hash, served_model=served, at=meta["at"],
                                           batch_id=batch_id, priced_at="standard")
                except Stop as exc:
                    self.block(str(exc), batch_id=batch_id)
                    append(self.folder / "errors.jsonl", dict(meta, reason=str(exc)))
                    raise
            text = "".join(bk.text for bk in msg.content if bk.type == "text")
            reason, answer = None, None
            if ended != "end_turn" or not text.strip():
                reason = ended if ended != "end_turn" else "empty reply"
            else:
                try:
                    answer = self.check(item, text)
                except ValueError:
                    reason = "invalid reply"
            if reason:
                append(self.folder / "errors.jsonl", dict(meta, reason=reason))
            else:
                append(self.folder / "outputs.jsonl", dict(meta, answer=answer, made_by=served,
                                                           served_model=served, stop_reason=ended))
                self.saved += 1
            n = self.simulate.get("crash_after_results")
            if n and self.simulate.get("crash") == "mid_collect" and len(seen) >= n:
                raise Stop("Simulated interruption while collecting results")
            n = self.simulate.get("crash_after")
            if n and self.saved >= n:
                raise Stop("Simulated interruption after durable output")
        if seen != set(want):
            self.block(f"batch {batch_id} returned {len(seen)} of {len(want)} results")
            raise Stop(f"Batch {batch_id} returned {len(seen)} of {len(want)} results; reconcile by hand")
        self.registry.add(event="collected", intent=intent_id, batch_id=batch_id, folder=self.key,
                          counts=dict(unpack(b.request_counts)))
        return True

    # ---------- main loop ----------
    def run(self):
        self.prepare()
        self.check_blocked()
        self.orphan_check()
        while True:
            with lock(self.registry.submit_lock):
                if self.registry.state().unresolved:
                    self.reconcile()
            progressed = False
            for intent_id, batch_id in self.open_batches():
                progressed |= self.collect(intent_id, batch_id)
                self.check_blocked()
            self.check_stop()
            s = self.registry.state()
            if self.key in s.cancelled:
                if not self.open_batches(s):
                    raise Stop("Cancel requested for this folder; finished batches collected. "
                               "Run `batchrun.py uncancel` to continue")
            else:
                todo = self.pending(s)
                if todo and not self.open_batches(s):
                    with lock(self.registry.submit_lock):
                        s = self.registry.state()
                        if not s.unresolved and not self.open_batches(s) and self.key not in s.cancelled:
                            self.submit(self.pending(s))
                            continue
                if not todo and not self.open_batches(s) and not [u for u in s.unresolved if self.mine(u)]:
                    break
            if not progressed:
                self.sleep(self.poll)
        return self.status()

    def status(self):
        st = R.status(self.folder, self.plan, self.ledger)
        st["unsent"] = len(rows(self.folder / "unsent.jsonl"))
        st["open_batches"] = [b for _, b in self.open_batches()]
        st["blocked"] = len(rows(self.folder / "blocked.jsonl"))
        return st


# ---------- a stand-in for the Batches API (smoke stage and tests) ----------
class FakeBatches:
    """Scripted Message Batches service. reply(custom_id, params) -> dict(kind=..., text=..., usage=..., model=..., stop=...).
    Results are fixed when first fetched, as the real service's are. clock_offset shifts the service's clock."""

    def __init__(self, reply, polls_to_end=1, clock_offset=timedelta(0)):
        self.reply, self.polls_to_end, self.offset = reply, polls_to_end, clock_offset
        self.store, self.order, self.created = {}, [], 0
        self.tag = uuid.uuid4().hex[:10]
        self.fail_create = []  # exceptions to raise on the next create calls
        self.fail_poll = []    # exceptions to raise on the next retrieve calls

    def create(self, requests, timeout=None):
        requests = list(requests)
        cids = [r["custom_id"] for r in requests]
        if not all(CID.fullmatch(c) for c in cids) or len(set(cids)) != len(cids):
            raise ValueError("invalid or repeated custom_id")
        if self.fail_create:
            exc = self.fail_create.pop(0)
            if getattr(exc, "after_create", False):
                self._make(requests)
            raise exc
        return self._make(requests)

    def _make(self, requests):
        self.created += 1
        bid = f"msgbatch_fake{self.created:04d}_{self.tag}"  # unique across processes, like real batch ids
        self.store[bid] = dict(requests=list(requests), at=now() + self.offset, polls=0, canceled=False, results=None)
        self.order.insert(0, bid)
        return self.retrieve(bid, count=False)

    def retrieve(self, bid, count=True):
        if count and self.fail_poll:
            raise self.fail_poll.pop(0)
        s = self.store[bid]
        if count:
            s["polls"] += 1
        ended = s["canceled"] or s["polls"] >= self.polls_to_end
        n = len(s["requests"])
        return NS(id=bid, created_at=s["at"], processing_status="ended" if ended else "in_progress",
                  request_counts=NS(model_dump=lambda n=n, e=ended: dict(processing=0 if e else n, succeeded=n if e else 0,
                                                                         errored=0, canceled=0, expired=0)))

    def list(self, limit=20):
        return [self.retrieve(b, count=False) for b in self.order]

    def cancel(self, bid):
        self.store[bid]["canceled"] = True
        return self.retrieve(bid, count=False)

    def results(self, bid):
        s = self.store[bid]
        if s["results"] is None:
            out = []
            for r in s["requests"]:
                d = dict(kind="canceled") if s["canceled"] else self.reply(r["custom_id"], r["params"])
                if d["kind"] == "succeeded":
                    msg = NS(id="msg_" + r["custom_id"][:12], model=d.get("model", r["params"]["model"]),
                             stop_reason=d.get("stop", "end_turn"), content=[NS(type="text", text=d["text"])],
                             usage=NS(model_dump=lambda u=d["usage"]: dict(u)))
                    out.append(NS(custom_id=r["custom_id"], result=NS(type="succeeded", message=msg)))
                else:
                    out.append(NS(custom_id=r["custom_id"], result=NS(
                        type=d["kind"], error=NS(error=NS(type=d.get("error_type", "api_error"))))))
            s["results"] = out
        return list(s["results"])


class FakeClient:
    def __init__(self, items=(), reply=None, polls_to_end=1, clock_offset=timedelta(0)):
        scripted = {custom_id(i["id"]): i.get("scripted_reply", "ok") for i in items}

        def default(cid, params):
            text = scripted.get(cid, "ok")
            return dict(kind="succeeded", text=text, usage=dict(
                input_tokens=max(1, len(json.dumps(params["messages"])) // 4),
                output_tokens=max(1, len(text) // 3), service_tier="batch"))

        self.messages = NS(batches=FakeBatches(reply or default, polls_to_end, clock_offset))


def main():
    import importlib.util

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=["smoke", "canary", "pilot", "main", "status", "cancel", "uncancel",
                                     "resolve-orphan"])
    p.add_argument("--batch-id")
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--settings", required=True, type=Path)
    p.add_argument("--items", type=Path)
    p.add_argument("--project", type=Path)
    p.add_argument("--report-stage", choices=["smoke", "canary", "pilot", "main"], default="main")
    p.add_argument("--max-cost")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--poll", type=int, default=POLL)
    p.add_argument("--max-chunk", type=int, default=MAX_CHUNK)
    p.add_argument("--simulate", choices=["after_intent", "after_create", "mid_collect"])
    p.add_argument("--simulate-crash-after", type=int)
    a = p.parse_args()
    settings = json.loads(a.settings.read_text())
    if a.stage == "resolve-orphan":
        if not a.batch_id:
            p.error("--batch-id is required")
        Registry(a.study.resolve()).add(event="orphan_resolved", batch_id=a.batch_id,
                                        note="author checked in the Console: not a batch of this study")
        print(f"recorded: {a.batch_id} is not this study's batch")
        return 0
    if a.stage in ("cancel", "uncancel"):
        study = a.study.resolve()
        key = R.output_folder(study, a.report_stage, settings).relative_to(study).as_posix()
        reg = Registry(study)
        if a.stage == "uncancel":
            reg.add(event="cancel_cleared", folder=key)
            print(f"cancel cleared for {key}")
            return 0
        with lock(reg.submit_lock):  # waits for any create in progress to be recorded
            reg.add(event="cancel_requested", folder=key)
            s = reg.state()
        client = R.sdk_client()
        for i, it in s.intents.items():
            b = s.outcome.get(i)
            if it.get("folder") == key and b and i not in s.collected:
                try:
                    client.messages.batches.cancel(b)
                    print(f"cancel requested: {b}")
                except Exception as exc:  # e.g. it has already ended
                    print(f"cancel of {b} failed ({type(exc).__name__}); the run collects it")
        print("The run (or its next start) also cancels any batch adopted later, then stops.")
        return 0
    items = rows(a.items)
    if a.stage == "status":
        folder = R.output_folder(a.study, a.report_stage, settings)
        path = a.study / ("smoke-usage.jsonl" if a.report_stage == "smoke" else "usage.jsonl")
        budget = R.Ledger(path, settings["approved_cap"], settings["batch_price"])
        result = R.status(folder, [i["id"] for i in items], budget)
        result["unsent"] = len(rows(folder / "unsent.jsonl"))
        result["blocked"] = len(rows(folder / "blocked.jsonl"))
    else:
        if not a.project:
            p.error("--project is required to execute a stage")
        sys.path.insert(0, str(a.project.resolve().parent))
        spec = importlib.util.spec_from_file_location("project", a.project)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sim = {}
        if a.simulate:
            sim["crash"] = a.simulate
            sim["crash_after_results"] = 3
        if a.simulate_crash_after:
            sim["crash_after"] = a.simulate_crash_after
        result = execute(a.study, settings, items, module.build, module.check, stage=a.stage, yes=a.yes,
                         cap=a.max_cost, poll=a.poll, max_chunk=a.max_chunk, simulate=sim)
    print(json.dumps(result, indent=2))
    return int(bool(result["missing"] or result["duplicates"]))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Stop, R.BudgetError) as exc:
        sys.exit(f"STOP: {exc}")
