"""preflight.py against a stand-in network: nothing leaves the machine."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import preflight as P  # noqa: E402

KEY = "placeholder-test-value-000000"


@pytest.fixture
def reqs(tmp_path):
    p = tmp_path / "sample.jsonl"
    p.write_text("\n".join(json.dumps({"model": "x", "max_tokens": 1024, "messages": [
        {"role": "user", "content": "notice text " * n}]}) for n in (10, 40)) + "\n")
    return p


class Net:
    """Records calls; `routes` maps (method, path suffix) to a response or an HTTPFail."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, method, url, hdrs, body=None, timeout=60):
        self.calls.append((method, url, body))
        for (m, suffix), out in self.routes.items():
            if m == method and url.endswith(suffix):
                if isinstance(out, Exception):
                    raise out
                return out(body) if callable(out) else out
        raise AssertionError(f"unexpected call {method} {url}")


def run(monkeypatch, net, argv, env=None):
    for k in P.KEY_ENV.values():
        if k:
            monkeypatch.delenv(k, raising=False)
    for v in env or {}:
        monkeypatch.setenv(v, env[v])
    monkeypatch.setattr(P, "http", net)
    return P.main(argv)


def anthropic_ok(count=1600):
    return {("GET", "/v1/models/claude-haiku-5-5"): {"id": "claude-haiku-5-5"},
            ("POST", "/v1/messages/count_tokens"): {"input_tokens": count}}


def test_a_missing_key_refuses_before_any_call(monkeypatch, reqs, tmp_path):
    net = Net({})
    out = tmp_path / "pf.json"
    code = run(monkeypatch, net, ["check", "--provider", "anthropic", "--models",
                                  "claude-haiku-5-5", "--requests", str(reqs), "--out", str(out)])
    assert code == 2 and net.calls == []
    assert json.loads(out.read_text())["verdict"] == "refuse"


def test_counts_within_the_assumption_pass_and_above_it_warn(monkeypatch, reqs, tmp_path):
    out = tmp_path / "pf.json"
    argv = ["check", "--provider", "anthropic", "--models", "claude-haiku-5-5", "--requests",
            str(reqs), "--assumed-input-tokens", "2200", "--out", str(out)]
    net = Net(anthropic_ok(1600))
    assert run(monkeypatch, net, argv, {"ANTHROPIC_API_KEY": KEY}) == 0
    counted = [b for m, u, b in net.calls if u.endswith("count_tokens")]
    assert counted and all("max_tokens" not in b for b in counted)
    assert run(monkeypatch, Net(anthropic_ok(2000)), argv, {"ANTHROPIC_API_KEY": KEY}) == 1
    doc = json.loads(out.read_text())
    assert any("raise the assumption" in c["detail"] for c in doc["check"]["checks"])


def test_account_errors_refuse(monkeypatch, reqs, tmp_path):
    for status, words in ((401, "key rejected"), (404, "model or host not found"),
                          (402, "out of credit")):
        net = Net({("GET", "/v1/models/claude-haiku-5-5"): P.HTTPFail(status, "no")})
        out = tmp_path / f"{status}.json"
        code = run(monkeypatch, net, ["check", "--provider", "anthropic", "--models",
                                      "claude-haiku-5-5", "--requests", str(reqs), "--out",
                                      str(out)], {"ANTHROPIC_API_KEY": KEY})
        checks = json.loads(out.read_text())["check"]["checks"]
        assert code == 2 and any(c["status"] == "refuse" and c["detail"] == words
                                 for c in checks)


def test_openrouter_unknown_model_refuses_and_a_low_key_limit_warns(monkeypatch, reqs, tmp_path):
    out = tmp_path / "pf.json"
    base = ["check", "--provider", "openrouter", "--requests", str(reqs), "--cap", "10",
            "--assumed-input-tokens", "5000", "--out", str(out)]
    routes = {("GET", "/api/v1/key"): {"data": {"usage": 1.0, "limit_remaining": 4.0}},
              ("GET", "/api/v1/models"): {"data": [{"id": "mistralai/mistral-medium-3.5"}]}}
    code = run(monkeypatch, Net(routes), base + ["--models", "mistralai/nope"],
               {"OPENROUTER_API_KEY": KEY})
    checks = json.loads(out.read_text())["check"]["checks"]
    assert code == 2 and any(c["name"] == "key spending limit" and c["status"] == "warn"
                             for c in checks)
    out.unlink()
    code = run(monkeypatch, Net(routes), base + ["--models", "mistralai/mistral-medium-3.5"],
               {"OPENROUTER_API_KEY": KEY})
    assert code == 1                      # the low limit and the rough count only warn


def test_ollama_needs_no_key(monkeypatch, reqs, tmp_path):
    net = Net({("GET", "/api/tags"): {"models": [{"name": "phi4:latest"}]},
               ("POST", "/api/show"): {"digest": "abc"}})
    code = run(monkeypatch, net, ["check", "--provider", "ollama", "--models", "phi4",
                                  "--requests", str(reqs), "--out", str(tmp_path / "o.json")])
    assert code == 0


def canary_argv(reqs, out, ledger, cap="40", yes=True):
    a = ["canary", "--provider", "anthropic", "--models", "claude-haiku-5-5", "--requests",
         str(reqs), "--cap", cap, "--ledger", str(ledger), "--input-price", "0.10",
         "--output-price", "0.50", "--assumed-input-tokens", "2200", "--out", str(out)]
    return a + (["--yes"] if yes else [])


def reply(stop="end_turn", text='{"kind": "abstain"}'):
    return {("POST", "/v1/messages"): {"content": [{"type": "text", "text": text}],
                                       "stop_reason": stop,
                                       "usage": {"input_tokens": 1600, "output_tokens": 80}}}


def test_the_canary_needs_yes_and_sends_nothing_without_it(monkeypatch, reqs, tmp_path):
    net = Net(reply())
    code = run(monkeypatch, net, canary_argv(reqs, tmp_path / "c.json", tmp_path / "u.jsonl",
                                             yes=False), {"ANTHROPIC_API_KEY": KEY})
    assert code == 2 and net.calls == []


def test_the_canary_refuses_past_the_cap(monkeypatch, reqs, tmp_path):
    ledger = tmp_path / "u.jsonl"
    ledger.write_text(json.dumps({"id": "x", "cost_usd": 39.9999}) + "\n")
    net = Net(reply())
    code = run(monkeypatch, net, canary_argv(reqs, tmp_path / "c.json", ledger),
               {"ANTHROPIC_API_KEY": KEY})
    assert code == 2 and net.calls == []


def test_the_canary_records_usage_in_the_shared_ledger(monkeypatch, reqs, tmp_path):
    ledger, out = tmp_path / "u.jsonl", tmp_path / "c.json"
    code = run(monkeypatch, Net(reply()), canary_argv(reqs, out, ledger) + ["--expect-json"],
               {"ANTHROPIC_API_KEY": KEY})
    assert code == 0
    line = json.loads(ledger.read_text())
    assert line["id"] == "canary-claude-haiku-5-5" and line["usage"]["input_tokens"] == 1600
    assert P.spent(ledger, 0.10, 0.50) == pytest.approx((1600 * 0.10 + 80 * 0.50) / 1e6)


def test_a_cut_off_or_unparsable_reply_warns(monkeypatch, reqs, tmp_path):
    for net in (Net(reply(stop="max_tokens")), Net(reply(text="not json"))):
        out = tmp_path / "w.json"
        out.unlink(missing_ok=True)
        code = run(monkeypatch, net, canary_argv(reqs, out, tmp_path / "u.jsonl")
                   + ["--expect-json"], {"ANTHROPIC_API_KEY": KEY})
        assert code == 1


def test_a_rejected_request_warns_and_no_credit_refuses(monkeypatch, reqs, tmp_path):
    out = tmp_path / "r.json"
    net = Net({("POST", "/v1/messages"): P.HTTPFail(400, "invalid_request_error")})
    assert run(monkeypatch, net, canary_argv(reqs, out, tmp_path / "u.jsonl"),
               {"ANTHROPIC_API_KEY": KEY}) == 1
    out.unlink()
    net = Net({("POST", "/v1/messages"): P.HTTPFail(402, "credit balance too low")})
    assert run(monkeypatch, net, canary_argv(reqs, out, tmp_path / "u.jsonl"),
               {"ANTHROPIC_API_KEY": KEY}) == 2


def test_one_result_file_holds_both_steps_and_never_the_key(monkeypatch, reqs, tmp_path, capsys):
    out, ledger = tmp_path / "pf.json", tmp_path / "u.jsonl"
    run(monkeypatch, Net(anthropic_ok()), ["check", "--provider", "anthropic", "--models",
        "claude-haiku-5-5", "--requests", str(reqs), "--assumed-input-tokens", "2200",
        "--out", str(out)], {"ANTHROPIC_API_KEY": KEY})
    run(monkeypatch, Net(reply(stop="refusal")), canary_argv(reqs, out, ledger),
        {"ANTHROPIC_API_KEY": KEY})
    doc = json.loads(out.read_text())
    assert doc["check"]["verdict"] == "pass" and doc["canary"]["verdict"] == "warn"
    assert doc["verdict"] == "warn"
    printed = capsys.readouterr().out
    assert KEY not in out.read_text() and KEY not in printed and KEY not in ledger.read_text()


def test_the_key_is_read_from_an_env_file(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"OTHER=1\nexport ANTHROPIC_API_KEY='{KEY}'\n")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert P.read_key("anthropic", str(env)) == KEY
    assert P.read_key("openai", str(env)) is None
