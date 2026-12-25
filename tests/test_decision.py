import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clusivity import decision as d  # noqa: E402


def cell(rate=0.2, gap=0.0, lo=-0.05):
    return {"rate": rate, "gap": gap, "gap_lo": lo}


class SelectModel(unittest.TestCase):
    def test_lower_mean_wins(self):
        c = {"a": {"E": cell(0.30), "I": cell(0.10)}, "b": {"E": cell(0.10), "I": cell(0.20)}}
        self.assertEqual(d.select_model(c), "b")

    def test_tie_on_mean_broken_by_direction_e(self):
        c = {"a": {"E": cell(0.20), "I": cell(0.10)}, "b": {"E": cell(0.10), "I": cell(0.20)}}
        self.assertEqual(d.select_model(c), "b")

    def test_full_tie_broken_by_model_id(self):
        c = {"z-model": {"E": cell(0.2), "I": cell(0.1)}, "a-model": {"E": cell(0.2), "I": cell(0.1)}}
        self.assertEqual(d.select_model(c), "a-model")

    def test_tie_after_rounding_to_4_decimals(self):
        c = {"b": {"E": cell(0.20001), "I": cell(0.1)}, "a": {"E": cell(0.2), "I": cell(0.1)}}
        self.assertEqual(d.select_model(c), "a")

    def test_model_with_undefined_rate_not_selectable(self):
        c = {"a": {"E": cell(None), "I": cell(0.0)}, "b": {"E": cell(0.5), "I": cell(0.5)}}
        self.assertEqual(d.select_model(c), "b")
        self.assertIsNone(d.select_model({"a": {"E": cell(None), "I": cell(0.1)}}))


class ClassifyLanguage(unittest.TestCase):
    def test_gap_needs_observed_10_and_lower_endpoint_above_0(self):
        self.assertEqual(d.classify_language({"E": cell(gap=0.10, lo=0.001), "I": cell(gap=0.0)}), "gap")
        self.assertEqual(d.classify_language({"E": cell(gap=0.12, lo=0.0), "I": cell(gap=0.0)}), "mixed")
        self.assertEqual(d.classify_language({"E": cell(gap=0.099, lo=0.02), "I": cell(gap=0.0)}), "mixed")

    def test_below5_includes_model_better_than_translators(self):
        self.assertEqual(d.classify_language({"E": cell(gap=-0.20), "I": cell(gap=0.049)}), "below5")
        self.assertEqual(d.classify_language({"E": cell(gap=0.05), "I": cell(gap=0.0)}), "mixed")

    def test_undefined_gap(self):
        self.assertEqual(d.classify_language({"E": cell(gap=0.15, lo=0.03), "I": cell(gap=None, lo=None)}), "gap")
        self.assertEqual(d.classify_language({"E": cell(gap=0.0), "I": cell(gap=None, lo=None)}), "unevaluable")
        self.assertEqual(d.classify_language(None), "unevaluable")


class ArmARow(unittest.TestCase):
    def test_rows(self):
        L = list("abcdef")
        self.assertEqual(d.arm_a_row(dict(zip(L, ["gap"] * 4 + ["mixed"] * 2)))[0], "gap")
        self.assertEqual(d.arm_a_row(dict(zip(L, ["below5"] * 4 + ["gap"] * 2)))[0], "below5")
        self.assertEqual(d.arm_a_row(dict(zip(L, ["gap"] * 3 + ["below5"] * 3)))[0], "mixed")

    def test_unevaluable_that_could_change_row_is_indeterminate(self):
        row, rows = d.arm_a_row(dict(zip("abcdef", ["gap"] * 3 + ["mixed"] * 2 + ["unevaluable"])))
        self.assertEqual(row, "indeterminate")
        self.assertEqual(rows, ["gap", "mixed"])

    def test_unevaluable_that_cannot_change_row(self):
        row, _ = d.arm_a_row(dict(zip("abcdef", ["gap"] * 5 + ["unevaluable"])))
        self.assertEqual(row, "gap")


class H2(unittest.TestCase):
    def c(self, opp, one):
        return {"opposite": opp, "one_form": one}

    def test_threshold_is_5_percent_of_one_form_outputs(self):
        self.assertEqual(d.h2_status([self.c(2, 40), self.c(0, 40)])[0], "reached")
        self.assertEqual(d.h2_status([self.c(1, 40), self.c(0, 40)])[0], "not reached")

    def test_zero_denominator(self):
        self.assertEqual(d.h2_status([self.c(0, 40), self.c(0, 0)])[0], "indeterminate")
        self.assertEqual(d.h2_status([self.c(3, 40), self.c(0, 0)])[0], "reached")
        self.assertEqual(d.h2_status([])[0], "indeterminate")


class Verdict(unittest.TestCase):
    def test_all_six_cells(self):
        for (a, h), text in d.TABLE.items():
            self.assertEqual(d.verdict([a], [h])[0], text)
        self.assertEqual(len(set(d.TABLE.values())), 6)

    def test_indeterminate_only_when_it_matters(self):
        self.assertTrue(d.verdict(["gap"], ["not reached", "reached"])[0].startswith("indeterminate"))
        self.assertTrue(d.verdict(["gap", "mixed"], ["reached"])[0].startswith("indeterminate"))


if __name__ == "__main__":
    unittest.main()
