"""Known-answer tests for the Stage 2 OpenRouter runner (scripts/orrun.py), with fake clients; no network."""
import importlib.util
import json
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("orrun", ROOT / "scripts/orrun.py")
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)

SETTINGS = {"model": "test/model-x", "short": "x", "condition": "default", "endpoint": "prov/fp8", "provider_name": "Prov",
            "reasoning": None, "max_tokens": 1000, "price": {"input": 1.0, "output": 2.0}, "approved_cap": "5",
            "estimate_per_call": "0.01", "seed": None, "prompt_version": "t", "commit": "c", "revision": "r"}


def item(i, gold="E"):
    return {"id": f"A-id-1-{i:04d}|sentence|x|default", "arm": "A", "lang": "id", "ctx": "sentence", "gold": gold,
            "source": "We are here today and we are happy.", "prompt": f"Translate sentence {i}.", "model": "test/model-x",
            "condition": "default", "scripted_reply": "Kami di sini."}


def ok(text="Kami di sini hari ini.", provider="Prov", model="test/model-x-2026", finish="stop", cost=0.001, ptok=10):
    return 200, {"id": "gen-1", "model": model, "provider": provider,
                 "choices": [{"message": {"content": text}, "finish_reason": finish}],
                 "usage": {"prompt_tokens": ptok, "completion_tokens": 5, "cost": cost,
                           "completion_tokens_details": {"reasoning_tokens": 3}}}, None


class Fake:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def post(self, body):
        assert body["provider"] == {"order": ["prov/fp8"], "allow_fallbacks": False, "require_parameters": True}
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


@pytest.fixture(autouse=True)
def tmp_study(tmp_path, monkeypatch):
    monkeypatch.setattr(O, "STUDY", tmp_path / "study")
    monkeypatch.setattr(O, "SLEEP", lambda s: None)
    return tmp_path


def spent():
    p = O.STUDY / "usage.jsonl"
    return O.balance(p)[0] if p.exists() else Decimal(0)


def folder(stage="main"):
    return O.output_folder(stage, SETTINGS)


def test_success_records_provenance_and_cost():
    res = O.run("main", SETTINGS, [item(1)], Fake([ok()]), Decimal("1"))
    assert res["stored"] == 1 and spent() == Decimal("0.001")
    r = O.rows(folder() / "outputs.jsonl")[0]
    assert r["provider"] == "Prov" and r["served_model"].startswith("test/model-x") and r["usage"]["reasoning_tokens"] == 3
    assert r["answer"]["label"] == "E" and r["answer"]["nfc"] is True and "via OpenRouter" in r["made_by"]


def test_wrong_provider_stops_and_is_billed():
    with pytest.raises(O.Stop, match="pinned"):
        O.run("main", SETTINGS, [item(1), item(2)], Fake([ok(provider="Other")]), Decimal("1"))
    assert not O.rows(folder() / "outputs.jsonl") and spent() == Decimal("0.001")


def test_rate_limit_waits_without_spending_an_attempt():
    f = Fake([(429, {"error": {"message": "slow down"}}, "1"), ok()])
    res = O.run("main", SETTINGS, [item(1)], f, Decimal("1"))
    assert res["stored"] == 1 and f.calls == 2 and spent() == Decimal("0.001")
    assert O.rows(folder() / "released.jsonl")[0]["waited"] is True


def test_service_errors_retry_and_book_the_worst_case():
    f = Fake([(502, {"error": {"message": "bad gateway"}}, None), ok()])
    res = O.run("main", SETTINGS, [item(1)], f, Decimal("1"))
    worst = O.worst_case(SETTINGS, item(1))
    assert res["stored"] == 1 and res["errors"] == {"service": 1}
    assert spent() == worst + Decimal("0.001")


def test_account_error_stops_and_releases():
    with pytest.raises(O.Stop, match="401"):
        O.run("main", SETTINGS, [item(1)], Fake([(401, {"error": {"message": "no key"}}, None)]), Decimal("1"))
    assert spent() == 0 and O.balance(O.STUDY / "usage.jsonl")[1] == 0


def test_truncation_is_an_error_not_an_output():
    res = O.run("main", SETTINGS, [item(1)], Fake([ok(finish="length")]), Decimal("1"))
    assert res["stored"] == 0 and res["errors"] == {"max_tokens": 1}


def test_cap_blocks_before_the_call():
    f = Fake([ok()])
    with pytest.raises(O.Stop, match="Cap"):
        O.run("main", SETTINGS, [item(1)], f, Decimal("0.0001"))
    assert f.calls == 0


def test_item_for_another_model_is_refused():
    bad = dict(item(1), model="other/model")
    with pytest.raises(O.Stop, match="another model"):
        O.run("main", SETTINGS, [bad], Fake([]), Decimal("1"))


def test_input_tokens_above_bound_stop_the_next_call():
    with pytest.raises(O.Stop, match="above the reservation bound"):
        O.run("main", SETTINGS, [item(1), item(2)], Fake([ok(ptok=10_000), ok()]), Decimal("1"))
    assert len(O.rows(folder() / "outputs.jsonl")) == 1


def test_crash_in_flight_then_reconcile_and_resume():
    items = [item(i) for i in range(1, 5)]
    with pytest.raises(KeyboardInterrupt):
        O.run("main", SETTINGS, items, Fake([ok(), KeyboardInterrupt()]), Decimal("1"))
    with pytest.raises(O.Stop, match="in flight"):
        O.run("main", SETTINGS, items, Fake([]), Decimal("1"))
    assert O.reconcile("main", SETTINGS) == 1
    before = spent()
    assert before == Decimal("0.001") + O.worst_case(SETTINGS, item(2))
    res = O.run("main", SETTINGS, items, Fake([ok(), ok(), ok()]), Decimal("1"))
    assert res["stored"] == 4 and res["duplicates"] == 0 and res["missing"] == 0


def test_parallel_workers_store_each_id_once():
    items = [item(i) for i in range(1, 41)]
    res = O.run("main", SETTINGS, items, Fake([ok() for _ in items]), Decimal("1"), workers=8)
    assert res["stored"] == 40 and res["duplicates"] == 0 and spent() == Decimal("0.040")


def test_build_sends_reasoning_only_when_set():
    assert "reasoning" not in O.build(SETTINGS, item(1))
    s = dict(SETTINGS, reasoning={"effort": "low"})
    b = O.build(s, item(1))
    assert b["reasoning"] == {"effort": "low"} and b["usage"] == {"include": True} and b["messages"][0]["content"] == item(1)["prompt"]


def test_out_of_credits_keeps_outputs_and_resumes():
    items = [item(i) for i in range(1, 11)]
    replies = [ok() for _ in range(4)] + [(402, {"error": {"message": "Insufficient credits"}}, None)] + [ok() for _ in range(10)]
    with pytest.raises(O.Stop, match="Out of OpenRouter credits"):
        O.run("main", SETTINGS, items, Fake(replies[:5]), Decimal("1"))
    kept = O.rows(folder() / "outputs.jsonl")
    assert len(kept) == 4 and O.balance(O.STUDY / "usage.jsonl")[1] == 0  # nothing left reserved
    assert "credits" in O.rows(folder() / "stops.jsonl")[-1]["reason"]
    res = O.run("main", SETTINGS, items, Fake([ok() for _ in range(6)]), Decimal("1"))  # after topping up
    assert res["stored"] == 10 and res["duplicates"] == 0 and spent() == Decimal("0.010")


def test_out_of_credits_with_parallel_workers():
    items = [item(i) for i in range(1, 31)]
    seq = [ok() for _ in range(12)] + [(402, {"error": {"message": "Insufficient credits"}}, None)] * 40
    with pytest.raises(O.Stop, match="credits"):
        O.run("main", SETTINGS, items, Fake(seq), Decimal("1"), workers=6)
    stored = len(O.rows(folder() / "outputs.jsonl"))
    assert stored >= 1 and O.balance(O.STUDY / "usage.jsonl")[1] == 0
    res = O.run("main", SETTINGS, items, Fake([ok() for _ in range(30 - stored)]), Decimal("1"), workers=6)
    assert res["stored"] == 30 and res["duplicates"] == 0


def test_provider_error_detail_is_recorded():
    err = (400, {"error": {"message": "Provider returned error", "metadata": {"raw": "reasoning_effort none not supported"}}}, None)
    with pytest.raises(O.Stop, match="not supported"):
        O.run("main", SETTINGS, [item(1)], Fake([err]), Decimal("1"))
    assert "not supported" in O.rows(folder() / "released.jsonl")[0]["message"]
