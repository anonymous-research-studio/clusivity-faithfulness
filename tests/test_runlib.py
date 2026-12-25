import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from types import SimpleNamespace as Obj

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gate
import preflight
import runlib as R
from resume_check import check as resume


def config(model="first"):
    return dict(
        model=model,
        approved_cap=1,
        estimate_per_call=0.01,
        seed=0,
        prompt_version="v1",
        commit="abc",
        price={"input": 1, "output": 2},
    )


def item(i):
    return dict(id=str(i), scripted_reply='"hello\u2028world"')


class Messages:
    def __init__(self, model, failures=None):
        self.model = model
        self.calls = 0
        self.failures = iter(failures or [])

    def count_tokens(self, **kwargs):
        return Obj(input_tokens=10)

    def create(self, **body):
        self.calls += 1
        problem = next(self.failures, None)
        if isinstance(problem, Exception):
            raise problem
        return Obj(
            model=self.model,
            stop_reason=problem or "end_turn",
            id="receipt",
            usage=Obj(model_dump=lambda: dict(input_tokens=10, output_tokens=5)),
            content=[Obj(type="text", text='"ok"')],
        )


def drive(root, items, cfg=None, messages=None, **opts):
    cfg = cfg or config()

    def build(it):
        return dict(
            model=cfg["model"],
            max_tokens=10,
            messages=[dict(role="user", content=it["id"])],
        )

    return R.execute(
        root,
        cfg,
        items,
        build,
        lambda it, t: json.loads(t),
        client=Obj(messages=messages),
        **opts,
    )


def test_scripted_crash_resume_and_hashes(tmp_path):
    data = [item(i) for i in range(3)]
    with pytest.raises(R.Stop, match="interruption"):
        drive(tmp_path, data, stage="smoke", simulate_crash_after=1)
    assert drive(tmp_path, data, stage="smoke")["stored"] == 3
    assert not (tmp_path / "usage.jsonl").exists()
    assert drive(tmp_path, data, stage="smoke")["duplicates"] == 0
    for items, cfg in [(data, dict(config(), seed=1)), ([item(1)], config())]:
        with pytest.raises(R.Stop, match="changed"):
            drive(tmp_path, items, cfg, stage="smoke")


def test_paid_gates_and_mixed_model_accounting(tmp_path):
    msgs = Messages("first")
    for opts in [{}, dict(yes=True, cap=2), dict(yes=True, cap=0.000001)]:
        with pytest.raises(R.Stop):
            drive(tmp_path, [item(1)], messages=msgs, stage="pilot", **opts)
    assert msgs.calls == 0
    for model, rate in [("first", 1), ("other", 4)]:
        cfg = config(model)
        cfg["price"]["input"] = rate
        drive(tmp_path, [item(1)], cfg, Messages(model), stage="pilot", yes=True, cap=1)
    assert [r["cost_usd"] for r in R.rows(tmp_path / "usage.jsonl")] == [
        0.00002,
        0.00005,
    ]


def test_concurrent_reservations(tmp_path):
    ledger = R.Ledger(tmp_path / "usage.jsonl", 0.001, {"input": 1, "output": 1})

    def reserve(_):
        try:
            return ledger.reserve("i", "m", 500, 500)
        except R.Stop:
            return None

    with ThreadPoolExecutor(4) as executor:
        won = list(filter(None, executor.map(reserve, range(4))))
    assert len(won) == 1
    ledger.release(won[0])
    assert reserve(0)


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404])
def test_setup_stops_before_second_call(tmp_path, status):
    exc = RuntimeError()
    exc.status_code = status
    msgs = Messages("first", [exc])
    with pytest.raises(R.Stop, match="Account"):
        drive(
            tmp_path, [item(0), item(1)], messages=msgs, stage="main", yes=True, cap=1
        )
    assert msgs.calls == 1
    assert not list(tmp_path.rglob("errors.jsonl"))
    assert (
        drive(
            tmp_path, [item(0), item(1)], messages=msgs, stage="main", yes=True, cap=1
        )["stored"]
        == 2
    )


def test_mismatch_records_spend_and_stops(tmp_path):
    with pytest.raises(R.Stop, match="Wrong served"):
        drive(
            tmp_path,
            [item(0)],
            messages=Messages("bad"),
            stage="pilot",
            yes=True,
            cap=1,
        )
    assert R.rows(tmp_path / "usage.billing-review.jsonl")[0]["served_model"] == "bad"
    with pytest.raises(R.Stop, match="billing review"):
        drive(
            tmp_path,
            [item(1)],
            messages=Messages("first"),
            stage="main",
            yes=True,
            cap=1,
        )
    assert not list(tmp_path.rglob("outputs.jsonl"))


def test_failed_replies_and_retry_count_persist(tmp_path):
    msgs = Messages("first", ["refusal"] * 3)
    for _ in range(2):
        result = drive(
            tmp_path, [item(0)], messages=msgs, stage="main", yes=True, cap=1
        )
        assert result["missing"] == ["0"] and result["retries"] == 2
        assert result["reasons"] == {"refusal": 3}
    assert msgs.calls == 3


def test_ten_failures_and_drift(tmp_path):
    msgs = Messages("first", ["max_tokens"] * 30)
    with pytest.raises(R.Stop, match="Ten consecutive"):
        drive(
            tmp_path,
            [item(i) for i in range(11)],
            messages=msgs,
            stage="pilot",
            yes=True,
            cap=1,
        )
    assert msgs.calls == 10
    msgs = Messages("first")
    with pytest.raises(R.Stop, match="1.5x"):
        drive(
            tmp_path / "drift",
            [item(i) for i in range(21)],
            dict(config(), estimate_per_call=0.00001),
            msgs,
            stage="main",
            yes=True,
            cap=1,
        )
    assert msgs.calls == 20


def test_price_tier_boundary():
    R.price_guard("claude-haiku-5-5", 100000, {})
    with pytest.raises(R.Stop, match="price tier"):
        R.price_guard("claude-haiku-5-5", 100001, {})


def test_physical_json_lines(tmp_path):
    path = tmp_path / "log"
    path.write_text('{"id":"a\u2028b","cost_usd":1}\n')
    assert preflight.load_requests(path)[0]["id"] == "a\u2028b"
    assert preflight.spent(path, 1, 1) == 1
    assert R.BudgetGuard(path, 2, 1, 1).spent() == 1
    assert resume(path, path)["ok"]


def test_gate_needs_real_matching_evidence(tmp_path):
    lines, ok = gate.render(tmp_path)
    assert not ok and lines.count("not done") == 6

    def put(name, value):
        (tmp_path / name).write_text(json.dumps(value))

    reviews = {
        k: dict(passed=True, files=["review.md"])
        for k in (
            "pilot",
            "hard_cap",
            "resume",
            "output_check",
            "provenance",
            "comparison",
        )
    }
    put("gate-evidence.json", reviews)
    pf = dict(provider="p", models=["m"], requests_sha256="hash", verdict="pass")
    put("preflight.json", dict(check=pf, canary=pf, verdict="pass"))
    for name in ("review.md", "preflight-comparison.md"):
        (tmp_path / name).write_text("review and evidence")
    (tmp_path / "pilot-ids.txt").write_text("i\n")
    row = dict(
        id="i",
        made_by="m",
        served_model="m",
        parameters={},
        seed=0,
        prompt_version="v1",
        at="now",
        settings_hash="s",
        item_hash="h",
    )
    R.append(tmp_path / "pilot-outputs.jsonl", row)
    assert gate.render(tmp_path)[1]
    (tmp_path / "pilot-outputs.jsonl").write_text(
        json.dumps(dict(row, made_by="scripted")) + "\n"
    )
    assert not gate.render(tmp_path)[1]
    put(
        "preflight.json",
        dict(check=pf, canary=dict(pf, requests_sha256="other"), verdict="pass"),
    )
    assert "not done" in gate.render(tmp_path)[0].partition("\n")[0]


def test_canary_prices_all_models_and_obeys_prior_reservations(tmp_path, monkeypatch):
    import test_preflight as fixtures

    sample = tmp_path / "sample"
    R.append(sample, dict(messages=[], max_tokens=4))
    ledger = tmp_path / "usage.jsonl"
    prices = tmp_path / "prices.json"
    prices.write_text(
        json.dumps(
            {"first": {"input": 1, "output": 2}, "second": {"input": 4, "output": 8}}
        )
    )
    args = [
        "canary",
        "--provider",
        "anthropic",
        "--models",
        "first",
        "second",
        "--prices",
        str(prices),
        "--requests",
        str(sample),
        "--ledger",
        str(ledger),
        "--cap",
        "1",
        "--yes",
        "--assumed-input-tokens",
        "100",
        "--out",
        str(tmp_path / "pf"),
    ]

    def reply(body):
        return dict(
            model=body["model"],
            stop_reason="end_turn",
            content=[dict(type="text", text="ok")],
            usage=dict(input_tokens=10, output_tokens=2),
        )

    net = fixtures.Net({("POST", "/v1/messages"): reply})
    assert fixtures.run(monkeypatch, net, args, {"ANTHROPIC_API_KEY": "fake"}) == 0
    assert [r["cost_usd"] for r in R.rows(ledger)] == [0.000014, 0.000056]
    budget = R.Ledger(ledger, 1, {"input": 1, "output": 1})
    budget.reserve("pending", "first", 999900, 30)
    assert fixtures.run(monkeypatch, net, args, {"ANTHROPIC_API_KEY": "fake"}) == 2
    assert len(net.calls) == 2


def test_legacy_costs_fail_closed(tmp_path):
    path = tmp_path / "usage.jsonl"
    R.append(path, dict(input_tokens=1500, output_tokens=40))
    with pytest.raises(R.Stop, match="Historical usage"):
        R.Ledger(path, 1, {"input": 1, "output": 1}).reserve("i", "m", 10, 5)


def test_canary_one_dispatch_and_check_tiers_before_send(tmp_path):
    msgs = Messages("first", ["refusal"] * 3)
    result = drive(tmp_path, [item(0)], messages=msgs, stage="canary", yes=True, cap=1)
    assert msgs.calls == 1 and result["errors"] == 1
    with pytest.raises(R.Stop, match="price tier"):
        drive(
            tmp_path,
            [item(1)],
            dict(config(), price={"input": 1, "output": 1, "max_input_tokens": 10}),
            msgs,
            stage="pilot",
            yes=True,
            cap=1,
        )
    assert msgs.calls == 1


def test_timeout_hold_survives_and_status_exposes_uncertain_billing(tmp_path):
    msgs = Messages("first", [TimeoutError()])
    result = drive(tmp_path, [item(0)], messages=msgs, stage="main", yes=True, cap=1)
    assert result["stored"] == 1 and result["retries"] == 1
    assert result["study_reserved_usd"] > result["study_spent_usd"] > 0


# Project additions (clusivity, 2026-12-10)
@pytest.mark.parametrize("status", [429, 529])
def test_rate_limit_waits_without_spending_attempts(tmp_path, monkeypatch, status):
    slept = []
    monkeypatch.setattr(R, "SLEEP", slept.append)
    exc = RuntimeError()
    exc.status_code = status
    exc.response = Obj(headers={"retry-after": "7"})
    msgs = Messages("first", [exc] * 5)
    result = drive(tmp_path, [item(0), item(1)], messages=msgs, stage="main", yes=True, cap=1)
    assert result["stored"] == 2 and result["errors"] == 0 and result["retries"] == 0
    assert slept == [7.0] * 5 and msgs.calls == 7
    assert result["study_reserved_usd"] == 0.0
    # a restart after waits is not mistaken for an interrupted request
    assert drive(tmp_path, [item(0), item(1)], messages=msgs, stage="main", yes=True, cap=1)["stored"] == 2


def test_rate_limit_gives_up_after_wait_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "SLEEP", lambda s: None)
    exc = RuntimeError()
    exc.status_code = 429
    msgs = Messages("first", [exc] * (R.WAIT_LIMIT + 3))
    result = drive(tmp_path, [item(0)], messages=msgs, stage="main", yes=True, cap=1)
    assert result["missing"] == ["0"] and result["reasons"] == {"service error (429)": 3}
    assert msgs.calls == R.WAIT_LIMIT + 3


def test_backoff_without_retry_after_is_bounded():
    assert [R.wait_seconds(RuntimeError(), n) for n in range(6)] == [5, 10, 20, 40, 60, 60]
