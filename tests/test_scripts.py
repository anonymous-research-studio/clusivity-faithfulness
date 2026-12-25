import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import budget_guard  # noqa: E402
import estimate  # noqa: E402
import resume_check  # noqa: E402


def run(module, *args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = module.main([str(a) for a in args])
        except SystemExit as exc:  # argparse errors
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class TempDir(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def write(self, name, text):
        p = Path(self.dir.name) / name
        p.write_text(text, encoding="utf-8")
        return p

    def jsonl(self, name, rows):
        return self.write(name, "".join(json.dumps(r) + "\n" for r in rows))


class Estimate(TempDir):
    BASE = ["--calls", 1000, "--input-tokens", 1000, "--output-tokens", 200]

    def test_refuses_without_prices(self):
        code, out, err = run(estimate, *self.BASE)
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", err)
        self.assertEqual(out, "")

    def test_refuses_with_only_one_price(self):
        code, _, err = run(estimate, *self.BASE, "--input-price", 3)
        self.assertEqual(code, 2)
        self.assertIn("no prices", err)

    def test_zero_prices_allowed_for_local(self):
        code, out, _ = run(estimate, *self.BASE, "--input-price", 0, "--output-price", 0)
        self.assertEqual(code, 0)
        self.assertIn("$0.00 to $0.00", out)

    def test_cost_and_time_ranges(self):
        r = estimate.estimate(1000, 1_000_000, 200_000, 3.0, 15.0, concurrency=4,
                              seconds_per_call=2.0, retry_rate=0.1, margin=0.5)
        self.assertAlmostEqual(r["cost_low"], 6.0)          # 3 + 3
        self.assertAlmostEqual(r["cost_high"], 6.0 * 1.1 * 1.5)
        self.assertEqual(r["calls_with_retries"], 1100)
        self.assertEqual(r["time_low_s"], 250 * 2.0)
        self.assertAlmostEqual(r["time_high_s"], 275 * 2.0 * 1.5)

    def test_time_unknown_without_seconds(self):
        code, out, _ = run(estimate, *self.BASE, "--input-price", 3,
                           "--output-price", 15)
        self.assertEqual(code, 0)
        self.assertIn("Time: unknown", out)
        self.assertIn("NOT STATED", out)

    def test_requests_rough_count_is_labelled(self):
        p = self.jsonl("req.jsonl", [
            {"id": "a", "model": "m", "messages": [{"role": "user", "content": "x" * 396}]},
            {"id": "b", "input_tokens": 50, "output_tokens": 10},
        ])
        code, out, _ = run(estimate, "--requests", p, "--output-tokens", 20,
                           "--input-price", 1, "--output-price", 1, "--json")
        self.assertEqual(code, 0)
        r = json.loads(out)
        self.assertEqual(r["calls"], 2)
        self.assertEqual(r["input_tokens"], 100 + 50)   # (396 + 4 for "user") / 4
        self.assertEqual(r["output_tokens"], 20 + 10)
        self.assertTrue(any("ROUGH" in n for n in r["notes"]))

    def test_requests_repeats_and_max_tokens(self):
        p = self.jsonl("req.jsonl", [{"id": "a", "input_tokens": 10, "max_tokens": 100}])
        code, out, _ = run(estimate, "--requests", p, "--repeats", 3,
                           "--input-price", 1, "--output-price", 1, "--json")
        r = json.loads(out)
        self.assertEqual((r["calls"], r["input_tokens"], r["output_tokens"]), (3, 30, 300))
        self.assertTrue(any("ceiling" in n for n in r["notes"]))

    def test_requests_malformed_line_refused(self):
        p = self.write("req.jsonl", '{"id": "a", "input_tokens": 1, "output_tokens": 1}\nnot json\n')
        code, _, err = run(estimate, "--requests", p, "--input-price", 1,
                           "--output-price", 1)
        self.assertEqual(code, 2)
        self.assertIn("malformed", err)

    def test_bad_retry_rate_refused(self):
        code, _, err = run(estimate, *self.BASE, "--input-price", 1,
                           "--output-price", 1, "--retry-rate", 5)
        self.assertEqual(code, 2)


class Guard(TempDir):
    PRICES = dict(input_price="3", output_price="15")

    def guard(self, rows, cap="1", **kw):
        log = self.jsonl("usage.jsonl", rows)
        return budget_guard.BudgetGuard(log, cap, **{**self.PRICES, **kw}), log

    def test_spent_from_reported_usage_shapes(self):
        g, _ = self.guard([
            {"id": 1, "input_tokens": 100_000, "output_tokens": 0},                # 0.30
            {"id": 2, "usage": {"input_tokens": 0, "output_tokens": 10_000}},      # 0.15
            {"id": 3, "usage": {"prompt_tokens": 100_000, "completion_tokens": 0}},  # 0.30
            {"id": 4, "cost_usd": 0.05},
        ])
        self.assertEqual(g.spent(), Decimal("0.80"))

    def test_cap_exactly_reached_by_next_call_is_ok(self):
        # spent 0.90; next call 100k input tokens at $3/M = 0.30 -> total exactly 1.20
        g, _ = self.guard([{"id": 1, "input_tokens": 300_000, "output_tokens": 0}], cap="1.2")
        s = g.check(next_input_tokens=100_000, next_output_tokens=0)
        self.assertTrue(s.ok, s.message())
        self.assertEqual(s.spent + s.next_cost, Decimal("1.2"))

    def test_cap_already_reached_stops(self):
        g, _ = self.guard([{"id": 1, "input_tokens": 333_333, "output_tokens": 1}])
        # 333_333*3 + 1*15 = 1_000_014 / 1M = 1.000014 > cap; and exactly-equal case:
        g2, _ = self.guard([{"id": 1, "input_tokens": 0, "output_tokens": 0, "cost_usd": 1}])
        self.assertFalse(g.check(0, 0).ok)
        s = g2.check(0, 0)
        self.assertFalse(s.ok)
        self.assertIn("cap reached", s.message())

    def test_next_call_over_cap_stops(self):
        g, _ = self.guard([{"id": 1, "input_tokens": 300_000, "output_tokens": 0}], cap="1.2")
        s = g.check(next_input_tokens=100_001, next_output_tokens=0)
        self.assertFalse(s.ok)
        with self.assertRaises(budget_guard.BudgetExceeded):
            g.require(next_input_tokens=100_001, next_output_tokens=0)

    def test_in_flight_multiplies(self):
        g, _ = self.guard([], cap="1.2")
        self.assertTrue(g.check(100_000, 0, in_flight=4).ok)    # 4 x 0.30 = 1.20
        self.assertFalse(g.check(100_000, 0, in_flight=5).ok)

    def test_malformed_log_fails_closed(self):
        log = self.write("usage.jsonl", '{"id": 1, "input_tokens": 5, "output_tokens": 5}\n{oops\n')
        g = budget_guard.BudgetGuard(log, "1", **self.PRICES)
        with self.assertRaises(budget_guard.BudgetError):
            g.spent()
        code, _, err = run(budget_guard, "--log", log, "--cap", 1, "--input-price", 3,
                           "--output-price", 15, "--next-input", 1, "--next-output", 1)
        self.assertEqual(code, 2)
        self.assertIn("malformed", err)

    def test_cache_tokens_without_cache_price_fail_closed(self):
        g, _ = self.guard([{"id": 1, "usage": {"input_tokens": 1, "output_tokens": 1,
                                               "cache_read_input_tokens": 500}}])
        with self.assertRaises(budget_guard.BudgetError):
            g.spent()
        g2, _ = self.guard([{"id": 1, "usage": {"input_tokens": 0, "output_tokens": 0,
                                                "cache_read_input_tokens": 1_000_000}}],
                           cache_read_price="0.3")
        self.assertEqual(g2.spent(), Decimal("0.3"))

    def test_record_appends_counts_only(self):
        g, log = self.guard([])
        g.record("item-1", {"input_tokens": 10, "output_tokens": 5,
                            "server_tool_use": object()}, model="m-1")
        rows = [json.loads(l) for l in log.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "item-1")
        self.assertEqual(rows[0]["model"], "m-1")
        self.assertNotIn("server_tool_use", rows[0])
        with self.assertRaises(budget_guard.BudgetError):
            g.record("item-2", {"output_tokens": 5})
        self.assertEqual(len(log.read_text().splitlines()), 1)

    def test_record_is_thread_safe(self):
        g, log = self.guard([], cap="100")
        threads = [threading.Thread(target=g.record,
                                    args=(f"i{n}", {"input_tokens": 1, "output_tokens": 1}))
                   for n in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(log.read_text().splitlines()), 50)

    def test_cli_ok_and_stop_and_missing(self):
        log = self.jsonl("usage.jsonl", [{"id": 1, "input_tokens": 300_000, "output_tokens": 0}])
        common = ["--log", log, "--cap", "1.2", "--input-price", 3, "--output-price", 15]
        code, out, _ = run(budget_guard, *common, "--next-input", 100_000, "--next-output", 0)
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("OK spent $0.9000 of cap $1.2000"))
        code, out, _ = run(budget_guard, *common)   # assumes another 0.90 call
        self.assertEqual(code, 1)
        self.assertTrue(out.startswith("STOP"))
        code, _, err = run(budget_guard, "--log", Path(self.dir.name) / "nope.jsonl",
                           "--cap", 1, "--input-price", 3, "--output-price", 15,
                           "--next-input", 1, "--next-output", 1)
        self.assertEqual(code, 2)
        self.assertIn("not found", err)

    def test_cli_refuses_without_prices(self):
        log = self.jsonl("usage.jsonl", [])
        code, _, err = run(budget_guard, "--log", log, "--cap", 1)
        self.assertEqual(code, 2)
        self.assertIn("CANNOT COUNT", err)

    def test_empty_log_needs_next_tokens(self):
        g, _ = self.guard([])
        with self.assertRaises(budget_guard.BudgetError):
            g.check()

    def test_create_makes_empty_log(self):
        path = Path(self.dir.name) / "run" / "usage.jsonl"
        g = budget_guard.BudgetGuard(path, "5", create=True, **self.PRICES)
        self.assertTrue(path.exists())
        self.assertEqual(g.spent(), 0)

    def test_zero_or_bad_cap_refused(self):
        log = self.jsonl("usage.jsonl", [])
        for cap in ("0", "-1", "abc"):
            with self.assertRaises(budget_guard.BudgetError):
                budget_guard.BudgetGuard(log, cap, **self.PRICES)


class Resume(TempDir):
    def plan(self, ids):
        return self.write("plan.txt", "".join(f"{i}\n" for i in ids))

    def test_clean_pass(self):
        out = self.jsonl("out.jsonl", [{"id": i, "text": "x"} for i in ("a", "b", "c")])
        code, text, _ = run(resume_check, out, self.plan("abc"))
        self.assertEqual(code, 0)
        lines = text.strip().splitlines()
        self.assertTrue(lines[0].startswith("VERDICT: PASS"))
        self.assertEqual(lines[0], lines[-1])

    def test_duplicates_and_gaps(self):
        out = self.jsonl("out.jsonl", [{"id": "a"}, {"id": "b"}, {"id": "a"}])
        code, text, _ = run(resume_check, out, self.plan("abcd"))
        self.assertEqual(code, 1)
        lines = text.strip().splitlines()
        self.assertIn("1 duplicate id(s)", lines[0])
        self.assertIn("2 gap(s)", lines[0])
        self.assertIn("a: 2 times, lines 1, 3", text)
        self.assertIn("Gaps (2): c, d", text)
        self.assertEqual(lines[0], lines[-1])

    def test_malformed_and_cut_off_last_line(self):
        out = self.write("out.jsonl", '{"id": "a"}\n{"text": "no id"}\n{"id": "b"}\n{"id": "c", "te')
        code, text, _ = run(resume_check, out, self.plan("abc"))
        self.assertEqual(code, 1)
        self.assertIn("line 2: no usable 'id' field", text)
        self.assertIn("line 4: not valid JSON; last line with no newline", text)
        self.assertIn("1 gap(s)", text)

    def test_in_progress_gaps_do_not_fail_but_duplicates_do(self):
        out = self.jsonl("out.jsonl", [{"id": "a"}])
        code, text, _ = run(resume_check, out, self.plan("abc"), "--in-progress")
        self.assertEqual(code, 0)
        self.assertIn("2 not done yet", text)
        out2 = self.jsonl("out2.jsonl", [{"id": "a"}, {"id": "a"}])
        code, _, _ = run(resume_check, out2, self.plan("abc"), "--in-progress")
        self.assertEqual(code, 1)

    def test_unexpected_ids_and_numeric_ids(self):
        out = self.jsonl("out.jsonl", [{"id": 1}, {"id": 2}, {"id": 99}])
        code, text, _ = run(resume_check, out, self.plan([1, 2]))
        self.assertEqual(code, 1)
        self.assertIn("Not in the plan (1): 99", text)

    def test_plan_as_jsonl_and_custom_field(self):
        plan = self.jsonl("plan.jsonl", [{"custom_id": "x"}, {"custom_id": "y"}])
        out = self.jsonl("out.jsonl", [{"custom_id": "x"}, {"custom_id": "y"}])
        code, _, _ = run(resume_check, out, plan, "--id-field", "custom_id")
        self.assertEqual(code, 0)

    def test_repeated_plan_id_fails(self):
        out = self.jsonl("out.jsonl", [{"id": "a"}])
        code, text, _ = run(resume_check, out, self.plan(["a", "a"]))
        self.assertEqual(code, 1)
        self.assertIn("repeated in the plan", text)

    def test_unreadable_exit_2(self):
        missing = Path(self.dir.name) / "missing.jsonl"
        code, text, _ = run(resume_check, missing, self.plan("a"))
        self.assertEqual(code, 2)
        self.assertIn("UNREADABLE", text)
        binary = Path(self.dir.name) / "bin.jsonl"
        binary.write_bytes(b"\xff\xfe\x00bad")
        code, _, _ = run(resume_check, binary, self.plan("a"))
        self.assertEqual(code, 2)

    def test_empty_output_is_all_gaps(self):
        out = self.write("out.jsonl", "")
        code, text, _ = run(resume_check, out, self.plan("ab"))
        self.assertEqual(code, 1)
        self.assertIn("2 gap(s)", text)


if __name__ == "__main__":
    unittest.main()
