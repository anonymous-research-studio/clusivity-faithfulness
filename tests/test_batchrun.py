"""Tests for scripts/batchrun.py: every guard the Message Batches runner adds, against a scripted service
and against the SDK's own result types. No network, no spending."""
import json
import re
import sys
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import batchrun as BR  # noqa: E402
import runlib as R  # noqa: E402
from resume_check import check as resume  # noqa: E402

MODEL = "m-test"


def cfg(cap="10", est="0.01", **kw):
    d = dict(model=MODEL, approved_cap=cap, estimate_per_call=est, seed=None, prompt_version="t", commit="c",
             revision="r", price=dict(input=4, output=20, cache_write=None, cache_read=None, max_input_tokens=100000),
             batch_price=dict(input=2, output=10, cache_write=None, cache_read=None, max_input_tokens=100000))
    d.update(kw)
    return d


def items(n):
    return [dict(id=f"A-x-{k}|talk|{MODEL}", text=f"sentence {k}", scripted_reply=f"reply {k}") for k in range(n)]


def build(it):
    return dict(model=MODEL, max_tokens=100, messages=[{"role": "user", "content": it["text"]}])


def check(it, text):
    if text == "BAD":
        raise ValueError("bad")
    return {"t": text}


def ok(text="fine", inp=10, out=20, tier="batch", model=MODEL, stop="end_turn"):
    return dict(kind="succeeded", text=text, usage=dict(input_tokens=inp, output_tokens=out, service_tier=tier),
                model=model, stop=stop)


class Svc:
    """A scripted reply function with per-custom-id call counts."""

    def __init__(self, fn=None):
        self.calls, self.fn = {}, fn or (lambda cid, n: ok())

    def __call__(self, cid, params):
        n = self.calls[cid] = self.calls.get(cid, 0) + 1
        return self.fn(cid, n)


def client(fn=None, polls=1):
    c = BR.FakeClient(reply=Svc(fn), polls_to_end=polls)
    return c


def run(tmp, its, c, stage="pilot", cap="10", settings=None, **kw):
    kw.setdefault("sleep", lambda s: None)
    return BR.execute(tmp, settings or cfg(cap=cap), its, build, check, stage=stage, yes=True, cap=cap,
                      client=c, poll=0, **kw)


def folder(tmp, stage="pilot", settings=None):
    return R.output_folder(Path(tmp).resolve(), stage, settings or cfg())


def key(tmp, stage="pilot", settings=None):
    return folder(tmp, stage, settings).relative_to(Path(tmp).resolve()).as_posix()


class APIConnectionError(Exception):
    """Same class name as the SDK's network error, which polling retries."""


def usage_rows(tmp):
    return R.rows(Path(tmp).resolve() / "usage.jsonl")


def registry(tmp):
    return R.rows(Path(tmp).resolve() / "batches.jsonl")


def balance(tmp, cap="10"):
    L = R.Ledger(Path(tmp).resolve() / "usage.jsonl", cap, cfg()["batch_price"])
    return L.balance()


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(BR, "SETTLE_TIME", timedelta(0))


# ---------------------------------------------------------------- basic run and records
def test_full_run_records_and_resume_check(tmp_path):
    its = items(5)
    st = run(tmp_path, its, client())
    assert st["stored"] == 5 and not st["missing"] and st["duplicates"] == 0 and st["open_batches"] == []
    f = folder(tmp_path)
    outs = R.rows(f / "outputs.jsonl")
    assert {o["runner"] for o in outs} == {"batch"} and all(o["batch_id"] and o["custom_id"] for o in outs)
    assert all(o["made_by"] == MODEL and o["service_tier"] == "batch" for o in outs)
    plan = tmp_path / "planned.txt"
    plan.write_text("\n".join(i["id"] for i in its) + "\n")
    assert resume(f / "outputs.jsonl", plan)["ok"]
    assert [r["event"] for r in registry(tmp_path)] == ["intent", "submitted", "collected"]
    spent, held = balance(tmp_path)
    assert held == 0 and len(usage_rows(tmp_path)) == 5


def test_cost_is_batch_price(tmp_path):
    run(tmp_path, items(1), client(lambda cid, n: ok(inp=200, out=90)))
    (u,) = usage_rows(tmp_path)
    assert Decimal(str(u["cost_usd"])) == Decimal("0.0013")  # (200*2 + 90*10)/1e6, half of standard 0.0026
    assert u["price"]["input"] == 2 and u["batch_id"].startswith("msgbatch_")


def test_custom_ids_are_valid_and_stable():
    ids = [f"A-te-{k}-0001|talk|claude-opus-5-5" for k in range(2000)] + ["B-P01-E|ta|claude-sonnet-5-5"]
    cids = [BR.custom_id(i) for i in ids]
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", c) for c in cids)
    assert len(set(cids)) == len(cids) and BR.custom_id(ids[0]) == cids[0]


def test_smoke_uses_scripted_replies_and_separate_ledger(tmp_path):
    its = items(3)
    st = BR.execute(tmp_path, cfg(), its, build, check, stage="smoke", poll=0, sleep=lambda s: None)
    assert st["stored"] == 3
    outs = R.rows(folder(tmp_path, "smoke") / "outputs.jsonl")
    assert sorted(o["answer"]["t"] for o in outs) == ["reply 0", "reply 1", "reply 2"]
    assert not (tmp_path / "usage.jsonl").exists() and (tmp_path / "smoke-usage.jsonl").exists()


# ---------------------------------------------------------------- approval and configuration
def test_paid_stage_needs_yes_and_cap_within_approval(tmp_path):
    with pytest.raises(R.Stop, match="approval"):
        BR.execute(tmp_path, cfg(), items(1), build, check, stage="pilot", yes=False, cap="1", client=client())
    with pytest.raises(R.Stop, match="approval"):
        BR.execute(tmp_path, cfg(cap="5"), items(1), build, check, stage="pilot", yes=True, cap="6", client=client())


def test_canary_needs_exactly_one_item(tmp_path):
    with pytest.raises(R.Stop, match="one canary"):
        run(tmp_path, items(2), client(), stage="canary")


def test_missing_batch_price_refused(tmp_path):
    s = cfg()
    del s["batch_price"]
    with pytest.raises(R.Stop, match="batch_price"):
        run(tmp_path, items(1), client(), settings=s)


def test_cache_control_and_extra_params_refused(tmp_path):
    def b(it):
        return dict(model=MODEL, max_tokens=10, messages=[{"role": "user", "content": [
            {"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}]}])
    with pytest.raises(R.Stop, match="plain batch"):
        BR.execute(tmp_path, cfg(), items(1), b, check, stage="pilot", yes=True, cap="1", client=client())


def test_changed_items_or_settings_stop(tmp_path):
    run(tmp_path, items(2), client())
    changed = items(2)
    changed[0]["text"] = "different"
    with pytest.raises(R.Stop, match="changed"):
        run(tmp_path, changed, client())


# ---------------------------------------------------------------- hard cap
def test_cap_splits_work_into_rounds_and_is_never_exceeded(tmp_path):
    its = items(7)
    per = (BR.input_bound(build(its[0])) * 2 + 100 * 10) / 1_000_000  # one reservation at batch price
    cap = f"{per * 2.5:.6f}"  # two requests fit per round
    c = client()
    real_create = c.messages.batches.create

    def create(requests, timeout=None):
        spent, held = balance(tmp_path, cap)
        assert spent + held <= Decimal(cap)
        assert 1 <= len(requests) <= 2
        return real_create(requests)

    c.messages.batches.create = create
    st = run(tmp_path, its, c, cap=cap, settings=cfg(cap=cap))
    assert st["stored"] == 7 and c.messages.batches.created >= 4  # spend accumulates, so later rounds hold fewer


def test_cap_below_one_request_stops_before_any_batch(tmp_path):
    c = client()
    with pytest.raises(R.Stop, match="Cap"):
        run(tmp_path, items(3), c, cap="0.0001", settings=cfg(cap="0.0001"))
    assert c.messages.batches.created == 0 and balance(tmp_path, "0.0001")[1] == 0


def test_max_chunk_limits_batch_size(tmp_path):
    c = client()
    run(tmp_path, items(5), c, max_chunk=2)
    assert c.messages.batches.created == 3


def test_billing_review_blocks_new_batches(tmp_path):
    c = client(lambda cid, n: ok(model="someone-else"))
    with pytest.raises(R.Stop, match="Wrong served model"):
        run(tmp_path, items(2), c)
    assert (tmp_path / "usage.billing-review.jsonl").exists()
    with pytest.raises(R.Stop, match="Wrong served model"):
        run(tmp_path, items(2), c)  # a rerun stops again; it never settles the charge silently
    fresh = client()
    with pytest.raises(R.Stop, match="billing review"):
        run(tmp_path, items(2), fresh, settings=cfg(revision="other"))  # no new batch while a charge is unresolved
    assert fresh.messages.batches.created == 0


# ---------------------------------------------------------------- creation failures and reconciliation
class Err(Exception):
    def __init__(self, code=None, after_create=False):
        super().__init__(f"error {code}")
        self.status_code, self.after_create = code, after_create
        self.response = NS(headers={})


def test_crash_after_intent_voids_and_resends_once(tmp_path):
    c = client()
    with pytest.raises(R.Stop, match="after the intent"):
        run(tmp_path, items(3), c, simulate={"crash": "after_intent"})
    assert c.messages.batches.created == 0 and balance(tmp_path)[1] > 0
    st = run(tmp_path, items(3), c)
    assert st["stored"] == 3 and c.messages.batches.created == 1
    assert [r["event"] for r in registry(tmp_path)].count("void") == 1
    assert len(usage_rows(tmp_path)) == 3 and balance(tmp_path)[1] == 0


def test_crash_after_create_adopts_instead_of_resending(tmp_path):
    c = client()
    with pytest.raises(R.Stop, match="before its id was recorded"):
        run(tmp_path, items(3), c, simulate={"crash": "after_create"})
    st = run(tmp_path, items(3), c)
    assert st["stored"] == 3 and c.messages.batches.created == 1
    assert [r["event"] for r in registry(tmp_path)].count("adopted") == 1
    assert len(usage_rows(tmp_path)) == 3


def test_young_intent_is_not_voided(tmp_path, monkeypatch):
    monkeypatch.setattr(BR, "SETTLE_TIME", timedelta(hours=1))
    c = client()
    with pytest.raises(R.Stop):
        run(tmp_path, items(2), c, simulate={"crash": "after_intent"})
    slept = []

    def sleep(s):
        slept.append(s)
        if len(slept) > 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, items(2), c, sleep=sleep)
    assert "void" not in [r["event"] for r in registry(tmp_path)] and c.messages.batches.created == 0


def test_uncertain_create_that_happened_is_adopted(tmp_path):
    c = client()
    c.messages.batches.fail_create = [Err(None, after_create=True)]
    with pytest.raises(R.Stop, match="uncertain"):
        run(tmp_path, items(2), c)
    st = run(tmp_path, items(2), c)
    assert st["stored"] == 2 and c.messages.batches.created == 1


def test_uncertain_create_that_did_not_happen_is_resent(tmp_path):
    c = client()
    c.messages.batches.fail_create = [Err(None)]
    with pytest.raises(R.Stop, match="uncertain"):
        run(tmp_path, items(2), c)
    st = run(tmp_path, items(2), c)
    assert st["stored"] == 2 and c.messages.batches.created == 1


def test_two_unknown_candidate_batches_stop_for_a_person(tmp_path):
    c = client()
    with pytest.raises(R.Stop):
        run(tmp_path, items(2), c, simulate={"crash": "after_intent"})
    dummy = [{"custom_id": "x1", "params": build(items(1)[0])}, {"custom_id": "x2", "params": build(items(1)[0])}]
    c.messages.batches._make(dummy)
    c.messages.batches._make(dummy)
    with pytest.raises(R.Stop, match="Several unknown batches"):
        run(tmp_path, items(2), c)


def test_adopted_batch_with_foreign_custom_ids_stops(tmp_path):
    c = client()
    with pytest.raises(R.Stop):
        run(tmp_path, items(2), c, simulate={"crash": "after_intent"})
    dummy = [{"custom_id": "x1", "params": build(items(1)[0])}, {"custom_id": "x2", "params": build(items(1)[0])}]
    c.messages.batches._make(dummy)  # someone else's batch, same size, after the intent
    with pytest.raises(R.Stop, match="unexpected or repeated custom_id"):
        run(tmp_path, items(2), c)


def test_known_batches_are_never_adopted(tmp_path):
    c = client()
    run(tmp_path, items(2), c)  # a known, collected batch of the same size
    s2 = cfg(revision="other")
    with pytest.raises(R.Stop):
        run(tmp_path, items(2), c, settings=s2, simulate={"crash": "after_intent"})
    st = run(tmp_path, items(2), c, settings=s2)
    assert st["stored"] == 2 and c.messages.batches.created == 2  # voided and resent, not adopted


def test_create_rejected_releases_holds_and_stops(tmp_path):
    c = client()
    c.messages.batches.fail_create = [Err(400)]
    with pytest.raises(R.Stop, match="rejected"):
        run(tmp_path, items(2), c)
    assert balance(tmp_path)[1] == 0 and c.messages.batches.created == 0


def test_create_rate_limited_waits_then_succeeds(tmp_path):
    c = client()
    c.messages.batches.fail_create = [Err(429), Err(529)]
    slept = []
    st = run(tmp_path, items(2), c, sleep=slept.append)
    assert st["stored"] == 2 and len(slept) >= 2 and c.messages.batches.created == 1


# ---------------------------------------------------------------- collection
def test_waits_while_batch_in_progress(tmp_path):
    c = client(polls=4)
    slept = []
    st = run(tmp_path, items(2), c, sleep=slept.append)
    assert st["stored"] == 2 and len(slept) == 3


def test_kill_while_waiting_then_resume_collects_same_batch(tmp_path):
    c = client(polls=3)

    def die(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, items(2), c, sleep=die)
    st = run(tmp_path, items(2), c)
    assert st["stored"] == 2 and c.messages.batches.created == 1


def test_crash_mid_collection_never_settles_twice(tmp_path):
    c = client()
    with pytest.raises(R.Stop, match="while collecting"):
        run(tmp_path, items(5), c, simulate={"crash": "mid_collect", "crash_after_results": 2})
    assert len(usage_rows(tmp_path)) == 2
    st = run(tmp_path, items(5), c)
    assert st["stored"] == 5 and st["duplicates"] == 0 and len(usage_rows(tmp_path)) == 5


def test_crash_between_settle_and_output_writes_output_once(tmp_path):
    c = client()
    run(tmp_path, items(3), c)
    f = folder(tmp_path)
    lines = (f / "outputs.jsonl").read_text().splitlines(keepends=True)
    (f / "outputs.jsonl").write_text("".join(lines[:-1]))  # the last output never reached the disk
    reg = Path(tmp_path).resolve() / "batches.jsonl"
    reg.write_text("".join(l for l in reg.read_text().splitlines(keepends=True) if '"collected"' not in l))
    st = run(tmp_path, items(3), c)
    assert st["stored"] == 3 and st["duplicates"] == 0 and len(usage_rows(tmp_path)) == 3


def test_simulated_crash_after_outputs_for_the_gate(tmp_path):
    c = client()
    with pytest.raises(R.Stop, match="durable output"):
        run(tmp_path, items(4), c, simulate={"crash_after": 2})
    st = run(tmp_path, items(4), c)
    assert st["stored"] == 4 and len(usage_rows(tmp_path)) == 4


def test_unexpected_or_missing_results_stop(tmp_path):
    c = client()
    real = c.messages.batches.results
    c.messages.batches.results = lambda bid: real(bid)[:-1]
    with pytest.raises(R.Stop, match="returned 1 of 2"):
        run(tmp_path, items(2), c)
    c2 = client()
    real2 = c2.messages.batches.results
    c2.messages.batches.results = lambda bid: real2(bid) + real2(bid)[:1]
    with pytest.raises(R.Stop, match="repeated custom_id"):
        run(tmp_path / "b", items(2), c2)


def test_expired_and_canceled_are_unbilled_and_resent_without_using_attempts(tmp_path):
    first = BR.custom_id(items(3)[0]["id"])
    st = run(tmp_path, items(3), client(lambda cid, n: dict(kind="expired") if cid == first and n == 1
                                         else dict(kind="canceled") if cid == first and n == 2 else ok()))
    assert st["stored"] == 3 and st["errors"] == 0 and st["unsent"] == 2
    assert len(usage_rows(tmp_path)) == 3 and balance(tmp_path)[1] == 0


def test_repeatedly_unsent_item_stops(tmp_path):
    first = BR.custom_id(items(2)[0]["id"])
    with pytest.raises(R.Stop, match="left unsent 3 times"):
        run(tmp_path, items(2), client(lambda cid, n: dict(kind="expired") if cid == first else ok()))


def test_server_error_is_resent(tmp_path):
    first = BR.custom_id(items(2)[0]["id"])
    st = run(tmp_path, items(2), client(lambda cid, n: dict(kind="errored", error_type="api_error")
                                         if cid == first and n == 1 else ok()))
    assert st["stored"] == 2 and st["unsent"] == 1


def test_invalid_request_error_stops(tmp_path):
    with pytest.raises(R.Stop, match="invalid"):
        run(tmp_path, items(2), client(lambda cid, n: dict(kind="errored", error_type="invalid_request_error")))
    assert balance(tmp_path)[1] == 0


def test_standard_tier_is_charged_at_standard_price_and_stops(tmp_path):
    with pytest.raises(R.Stop, match="service tier"):
        run(tmp_path, items(1), client(lambda cid, n: ok(inp=200, out=90, tier="standard")))
    (u,) = usage_rows(tmp_path)
    assert Decimal(str(u["cost_usd"])) == Decimal("0.0026")


def test_input_beyond_reserved_bound_stops(tmp_path):
    with pytest.raises(R.Stop, match="exceed the reserved bound"):
        run(tmp_path, items(1), client(lambda cid, n: ok(inp=10**6)))


def test_bad_replies_use_attempts_and_give_up_after_three(tmp_path):
    st = run(tmp_path, items(1), client(lambda cid, n: ok(text="BAD")))
    assert st["stored"] == 0 and st["errors"] == 3 and st["missing"]


def test_max_tokens_and_empty_replies_are_errors(tmp_path):
    its = items(2)
    a, b = (BR.custom_id(i["id"]) for i in its)
    st = run(tmp_path, its, client(lambda cid, n: ok(stop="max_tokens") if cid == a and n == 1
                                    else ok(text=" ") if cid == b and n == 1 else ok()))
    assert st["stored"] == 2 and st["reasons"] == {"max_tokens": 1, "empty reply": 1}


def test_ten_consecutive_failures_stop(tmp_path):
    with pytest.raises(R.Stop, match="Ten consecutive"):
        run(tmp_path, items(12), client(lambda cid, n: ok(text="BAD")))


def test_drift_stop_before_next_batch(tmp_path):
    c = client(lambda cid, n: ok(inp=200, out=90))
    with pytest.raises(R.Stop, match="1.5x estimate"):
        run(tmp_path, items(25), c, settings=cfg(est="0.0001"), max_chunk=21)
    assert c.messages.batches.created == 1


def test_two_models_share_ledger_and_registry(tmp_path):
    c = client()
    s2 = dict(cfg(), model="m-two")

    def build2(it):
        return dict(build(it), model="m-two")

    run(tmp_path, items(2), c)
    c2 = client(lambda cid, n: ok(model="m-two"))
    BR.execute(tmp_path, s2, items(2), build2, check, stage="pilot", yes=True, cap="10", client=c2,
               poll=0, sleep=lambda s: None)
    models = {u["model"] for u in usage_rows(tmp_path)}
    assert models == {MODEL, "m-two"} and len(usage_rows(tmp_path)) == 4


# ---------------------------------------------------------------- real SDK result types
def test_real_sdk_objects_are_read_correctly(tmp_path):
    from anthropic.types.messages import MessageBatch, MessageBatchIndividualResponse

    its = items(3)
    cids = [BR.custom_id(i["id"]) for i in its]
    store = {}

    def msg(text):
        return {"id": "msg_1", "type": "message", "role": "assistant", "model": MODEL,
                "content": [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": text}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5, "service_tier": "batch",
                          "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}

    class Batches:
        created = 0

        def create(self, requests, timeout=None):
            Batches.created += 1
            store["req"] = list(requests)
            return self.retrieve(f"msgbatch_real{Batches.created}")

        def retrieve(self, bid):
            return MessageBatch.model_validate({
                "id": bid, "type": "message_batch", "processing_status": "ended",
                "request_counts": {"processing": 0, "succeeded": 2, "errored": 0, "canceled": 0, "expired": 1},
                "created_at": "2026-12-10T10:00:00Z", "ended_at": "2026-12-10T10:05:00Z",
                "expires_at": "2026-12-11T10:00:00Z", "archived_at": None, "cancel_initiated_at": None,
                "results_url": "https://example.invalid/results"})

        def results(self, bid):
            sent = [r["custom_id"] for r in store["req"]]
            out = []
            for cid in sent:
                if cid == cids[2] and Batches.created == 1:
                    res = {"type": "expired"}
                else:
                    res = {"type": "succeeded", "message": msg("hello " + cid[:4])}
                out.append(MessageBatchIndividualResponse.model_validate({"custom_id": cid, "result": res}))
            return out

        def list(self, limit=20):
            return []

    c = NS(messages=NS(batches=Batches()))
    st = run(tmp_path, its, c)
    assert st["stored"] == 3 and st["unsent"] == 1
    outs = R.rows(folder(tmp_path) / "outputs.jsonl")
    assert all(o["answer"]["t"].startswith("hello ") and o["request_id"] == "msg_1" for o in outs)
    assert all(u["usage"]["service_tier"] == "batch" for u in usage_rows(tmp_path))


def test_request_bodies_are_exactly_the_built_bodies(tmp_path):
    c = client()
    its = items(2)
    run(tmp_path, its, c)
    sent = c.messages.batches.store[c.messages.batches.order[-1]]["requests"]
    assert [r["params"] for r in sent] == [build(i) for i in its]
    assert [r["custom_id"] for r in sent] == [BR.custom_id(i["id"]) for i in its]


def test_duplicate_batch_id_from_api_stops(tmp_path):
    c = client()
    run(tmp_path, items(1), c)
    first = c.messages.batches.order[-1]
    real = c.messages.batches._make
    c.messages.batches._make = lambda reqs: (real(reqs), c.messages.batches.retrieve(first, count=False))[1]
    with pytest.raises(R.Stop, match="already recorded"):
        run(tmp_path, items(1), c, settings=cfg(revision="other"))


# ---------------------------------------------------------------- review findings (Dec 10, v2)
def other(rev="other"):
    return cfg(revision=rev)


def test_unresolved_intent_in_another_folder_is_reconciled_not_adopted_by_mistake(tmp_path):
    c = client()
    with pytest.raises(R.Stop):
        run(tmp_path, items(2), c, simulate={"crash": "after_intent"})       # folder A: intent, no batch
    st = run(tmp_path, items(2), c, settings=other())                         # folder B resolves A first
    assert st["stored"] == 2
    st = run(tmp_path, items(2), c)                                           # A resends its own requests
    assert st["stored"] == 2 and c.messages.batches.created == 2
    ev = [r["event"] for r in registry(tmp_path)]
    assert ev.count("void") == 1 and ev.count("adopted") == 0 and len(usage_rows(tmp_path)) == 4


def test_batch_created_by_another_folder_is_adopted_for_that_folder(tmp_path):
    c = client()
    with pytest.raises(R.Stop):
        run(tmp_path, items(2), c, simulate={"crash": "after_create"})       # folder A: batch exists, id unrecorded
    run(tmp_path, items(2), c, settings=other())                              # B adopts it on A's behalf, then runs
    st = run(tmp_path, items(2), c)                                           # A collects its adopted batch
    assert st["stored"] == 2 and c.messages.batches.created == 2 and len(usage_rows(tmp_path)) == 4
    adopted = [r for r in registry(tmp_path) if r["event"] == "adopted"]
    assert len(adopted) == 1 and adopted[0]["folder"] == key(tmp_path)


@pytest.mark.parametrize("minutes", [-20, 20])
def test_adoption_tolerates_clock_differences(tmp_path, minutes):
    c = BR.FakeClient(reply=Svc(), clock_offset=timedelta(minutes=minutes))
    with pytest.raises(R.Stop):
        run(tmp_path, items(3), c, simulate={"crash": "after_create"})
    st = run(tmp_path, items(3), c)
    assert st["stored"] == 3 and c.messages.batches.created == 1


def test_failed_create_is_not_voided_too_soon(tmp_path, monkeypatch):
    monkeypatch.setattr(BR, "SETTLE_TIME", timedelta(minutes=15))
    c = client()
    c.messages.batches.fail_create = [Err(None)]
    with pytest.raises(R.Stop, match="uncertain"):
        run(tmp_path, items(2), c)
    calls = []

    def sleep(sec):
        calls.append(sec)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, items(2), c, sleep=sleep)
    assert "void" not in [r["event"] for r in registry(tmp_path)] and c.messages.batches.created == 0


def test_orphan_batch_matching_a_voided_intent_stops_every_start(tmp_path):
    c = client()
    with pytest.raises(R.Stop):
        run(tmp_path, items(2), c, simulate={"crash": "after_intent"})
    st = run(tmp_path, items(2), c, max_chunk=1)   # voids the 2-request intent, then sends 1-request batches
    assert st["stored"] == 2
    c.messages.batches._make([{"custom_id": "late1", "params": build(items(1)[0])},
                              {"custom_id": "late2", "params": build(items(1)[0])}])  # it existed after all
    with pytest.raises(R.Stop, match="matches voided intent"):
        run(tmp_path, items(2), c)


def test_stop_reasons_survive_a_crash(tmp_path):
    c = client(lambda cid, n: ok(inp=200, out=90, tier="standard"))
    with pytest.raises(R.Stop):
        run(tmp_path, items(3), c, simulate={"crash": "mid_collect", "crash_after_results": 1})
    with pytest.raises(R.Stop, match="Folder blocked"):
        run(tmp_path, items(3), c)
    assert c.messages.batches.created == 1


def test_missing_service_tier_blocks(tmp_path):
    with pytest.raises(R.Stop, match="service tier None"):
        run(tmp_path, items(1), client(lambda cid, n: ok(tier=None)))


def test_cancel_collects_and_does_not_resend(tmp_path):
    c = client(polls=3)
    slept = []

    def sleep(_):
        slept.append(1)
        if len(slept) == 1:  # while the first batch runs, the author cancels this folder
            reg = BR.Registry(Path(tmp_path).resolve())
            reg.add(event="cancel_requested", folder=key(tmp_path))
            s = reg.state()
            for i in s.intents:
                c.messages.batches.cancel(s.outcome[i])

    with pytest.raises(R.Stop, match="Cancel requested"):
        run(tmp_path, items(3), c, sleep=sleep)
    assert c.messages.batches.created == 1 and len(R.rows(folder(tmp_path) / "unsent.jsonl")) == 3
    BR.Registry(Path(tmp_path).resolve()).add(event="cancel_cleared", folder=key(tmp_path))
    st = run(tmp_path, items(3), c)
    assert st["stored"] == 3 and c.messages.batches.created == 2


def test_probe_batch_is_small_and_reserved_at_standard_price(tmp_path):
    c = client()
    run(tmp_path, items(60), c)
    reg = [r for r in registry(tmp_path) if r["event"] == "intent"]
    assert len(reg[0]["requests"]) == BR.PROBE_CHUNK and reg[0]["probe"] is True
    assert reg[1]["probe"] is False and len(reg[1]["requests"]) == 60 - BR.PROBE_CHUNK
    holds = {r["reservation"]: Decimal(r["held"]) for r in R.rows(Path(tmp_path).resolve() / "usage.jsonl.reservations.jsonl")
             if r["held"] != "0"}
    by_id = {i["id"]: i for i in items(60)}
    for intent, (pin, pout) in ((reg[0], (4, 20)), (reg[1], (2, 10))):   # standard, then batch price
        for r in intent["requests"]:
            bound = BR.input_bound(build(by_id[r["id"]]))
            assert holds[r["reservation"]] == Decimal(bound * pin + 100 * pout) / 1_000_000


def test_input_bound_covers_the_whole_body():
    plain = dict(model=MODEL, max_tokens=10, messages=[{"role": "user", "content": "x"}])
    with_system = dict(plain, system="a long system prompt " * 50)
    assert BR.input_bound(with_system) > BR.input_bound(plain) + 900
    assert BR.input_bound(dict(plain, max_tokens=99999)) == BR.input_bound(plain)


def test_transient_polling_errors_are_retried(tmp_path):
    c = client()
    c.messages.batches.fail_poll = [Err(503), APIConnectionError("net"), Err(429)]
    st = run(tmp_path, items(2), c)
    assert st["stored"] == 2


def test_persistent_polling_errors_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(BR, "POLL_ERRORS", 3)
    c = client()
    c.messages.batches.fail_poll = [Err(503)] * 5
    with pytest.raises(R.Stop, match="polling errors"):
        run(tmp_path, items(2), c)


def test_results_gone_404_stops(tmp_path):
    c = client()
    c.messages.batches.fail_poll = [Err(404)]
    with pytest.raises(R.Stop, match="404"):
        run(tmp_path, items(2), c)


@pytest.mark.parametrize("err", ["not_found_error", "authentication_error", "permission_error", "billing_error",
                                 "request_too_large"])
def test_non_transient_batch_errors_block(tmp_path, err):
    with pytest.raises(R.Stop, match="Folder blocked"):
        run(tmp_path, items(2), client(lambda cid, n: dict(kind="errored", error_type=err)))


def test_fake_results_are_fixed_once_fetched(tmp_path):
    svc = Svc()
    c = BR.FakeClient(reply=svc)
    b = c.messages.batches.create([{"custom_id": "a1", "params": build(items(1)[0])}])
    c.messages.batches.retrieve(b.id)
    c.messages.batches.results(b.id)
    c.messages.batches.results(b.id)
    assert svc.calls == {"a1": 1}


# ---------------------------------------------------------------- second review (Dec 10, v3)
def test_moved_study_still_recognises_its_open_batch(tmp_path):
    import shutil
    c = client(polls=3)

    def die(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "planned", items(3), c, sleep=die)
    shutil.move(str(tmp_path / "planned"), str(tmp_path / "active"))
    st = run(tmp_path / "active", items(3), c)
    assert st["stored"] == 3 and c.messages.batches.created == 1 and len(usage_rows(tmp_path / "active")) == 3


def test_synchronous_runner_folder_is_refused(tmp_path):
    f = folder(tmp_path)
    f.mkdir(parents=True)
    R.append(f / "manifest.jsonl", {"settings_hash": "x", "items": {}})
    with pytest.raises(R.Stop, match="synchronous runner"):
        run(tmp_path, items(2), client())


def test_synchronous_in_flight_records_are_refused(tmp_path):
    run(tmp_path, items(1), client())
    R.append(folder(tmp_path) / "started.jsonl", {"id": "x", "reservation": "r"})
    with pytest.raises(R.Stop, match="in-flight"):
        run(tmp_path, items(1), client())


def test_synchronous_runner_refuses_a_batch_folder(tmp_path):
    run(tmp_path, items(2), client())
    with pytest.raises(R.Stop, match="Settings or items changed"):
        R.execute(tmp_path, cfg(), items(2), build, check, stage="pilot", yes=True, cap="10", client=object())


def test_second_answer_for_a_done_item_blocks(tmp_path):
    c = client()
    run(tmp_path, items(2), c)
    reg = Path(tmp_path).resolve() / "batches.jsonl"
    lines = reg.read_text().splitlines(keepends=True)
    intent = json.loads(next(l for l in lines if '"intent"' in l and '"requests"' in l))
    for r in intent["requests"]:  # pretend the batch's holds were never closed in this folder's records
        r["reservation"] = "new-" + r["reservation"]
    reg.write_text("".join(l for l in lines if '"collected"' not in l and '"requests": [' not in l)
                   + json.dumps(dict(intent, at=intent["at"])) + "\n")
    with pytest.raises(R.Stop, match="already has an output"):
        run(tmp_path, items(2), c)


def test_cancel_also_stops_a_batch_adopted_later(tmp_path):
    c = client(polls=3)
    with pytest.raises(R.Stop):
        run(tmp_path, items(3), c, simulate={"crash": "after_create"})
    BR.Registry(Path(tmp_path).resolve()).add(event="cancel_requested", folder=key(tmp_path))
    with pytest.raises(R.Stop, match="Cancel requested"):
        run(tmp_path, items(3), c)
    b = c.messages.batches
    assert b.created == 1 and b.store[b.order[0]]["canceled"] and len(usage_rows(tmp_path)) == 0


def test_alternating_poll_failures_still_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(BR, "POLL_ERRORS", 5)
    c = client()

    def broken(bid):
        raise APIConnectionError("results stream broke")

    c.messages.batches.results = broken
    with pytest.raises(R.Stop, match="polling errors on batch"):
        run(tmp_path, items(2), c)


def test_unexpected_exception_while_polling_is_not_retried(tmp_path):
    c = client()
    c.messages.batches.fail_poll = [ValueError("unexpected shape")]
    with pytest.raises(ValueError):
        run(tmp_path, items(2), c)


def test_block_for_error_type_is_rewritten_after_a_crash(tmp_path):
    c = client(lambda cid, n: dict(kind="errored", error_type="not_found_error"))
    with pytest.raises(R.Stop, match="Folder blocked"):
        run(tmp_path, items(1), c)
    (folder(tmp_path) / "blocked.jsonl").unlink()  # as if the block had never reached the disk
    reg = Path(tmp_path).resolve() / "batches.jsonl"
    reg.write_text("".join(l for l in reg.read_text().splitlines(keepends=True) if '"collected"' not in l))
    with pytest.raises(R.Stop, match="Folder blocked"):
        run(tmp_path, items(1), c)
    assert c.messages.batches.created == 1


def test_synchronous_ledger_rows_do_not_skip_the_probe(tmp_path):
    L = R.Ledger(Path(tmp_path).resolve() / "usage.jsonl", "10", cfg()["price"])
    t = L.reserve("x", MODEL, 10, 10)
    L.settle(t, "x", MODEL, {"input_tokens": 1, "output_tokens": 1}, settings_hash=R.digest(cfg()), served_model=MODEL)
    run(tmp_path, items(30), client())
    first = next(r for r in registry(tmp_path) if r["event"] == "intent")
    assert first["probe"] is True and len(first["requests"]) == BR.PROBE_CHUNK


# ---------------------------------------------------------------- third review (Dec 10, v4)
def test_smoke_runs_never_touch_the_real_registry(tmp_path):
    c = client()
    with pytest.raises(R.Stop):
        run(tmp_path, items(2), c, simulate={"crash": "after_create"})   # a real unresolved intent
    before = (Path(tmp_path).resolve() / "batches.jsonl").read_text()
    BR.execute(tmp_path, cfg(), items(2), build, check, stage="smoke", poll=0, sleep=lambda s: None)
    assert (Path(tmp_path).resolve() / "batches.jsonl").read_text() == before
    assert (Path(tmp_path).resolve() / "smoke-batches.jsonl").exists()
    st = run(tmp_path, items(2), c)
    assert st["stored"] == 2 and c.messages.batches.created == 1


def test_every_folder_starts_with_its_own_probe(tmp_path):
    c = client()
    run(tmp_path, items(30), c)                       # pilot folder: probe, then the rest
    run(tmp_path, items(30), c, stage="main")         # main folder, same settings: probes again
    intents = [r for r in registry(tmp_path) if r["event"] == "intent"]
    main_first = next(r for r in intents if r["folder"] == key(tmp_path, "main"))
    assert main_first["probe"] is True and len(main_first["requests"]) == BR.PROBE_CHUNK


def test_standard_priced_rows_record_the_standard_price(tmp_path):
    with pytest.raises(R.Stop):
        run(tmp_path, items(1), client(lambda cid, n: ok(inp=200, out=90, tier="standard")))
    (u,) = usage_rows(tmp_path)
    assert u["price"]["input"] == 4 and u["priced_at"] == "standard"


class TransportError(Exception):
    """Same class name as httpx's base network error, raised while streaming results."""


def test_stream_transport_errors_are_retried(tmp_path):
    c = client()
    c.messages.batches.fail_poll = [TransportError("connection dropped")]
    assert run(tmp_path, items(2), c)["stored"] == 2


def test_resolved_orphan_no_longer_stops(tmp_path):
    c = client()
    with pytest.raises(R.Stop):
        run(tmp_path, items(2), c, simulate={"crash": "after_intent"})
    run(tmp_path, items(2), c, max_chunk=1)
    late = c.messages.batches._make([{"custom_id": "o1", "params": build(items(1)[0])},
                                     {"custom_id": "o2", "params": build(items(1)[0])}])
    with pytest.raises(R.Stop, match="resolve-orphan"):
        run(tmp_path, items(2), c)
    BR.Registry(Path(tmp_path).resolve()).add(event="orphan_resolved", batch_id=late.id)
    assert run(tmp_path, items(2), c)["stored"] == 2

