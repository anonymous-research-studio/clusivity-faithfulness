"""Go / no-go rules of PREREG sections 3 and 5 (settled Dec 10, 2026). Pure functions; scripts/03_score.py calls them.

Arm A, per language, at full-talk context:
  1. Select the better model: lowest mean of its two directional opposite-form rates; ties broken by the
     lower direction-E rate, then by model id (alphabetical). Rates are compared rounded to 4 decimals.
     Only a model with both directional rates defined can be selected.
  2. Classify the language for the selected model:
     "gap"        some direction has an observed gap >= +10 points and a paired 95% interval whose lower
                  endpoint is above 0;
     "below5"     the observed model-minus-translator gap is below +5 points in both directions;
     "mixed"      neither;
     "unevaluable" no model can be selected, or no direction meets "gap" while some direction's gap is
                  undefined (a zero one-form denominator for the model or the translators).
  3. Row: "gap" if at least MIN_LANGS languages show a gap, "below5" if at least MIN_LANGS are below5,
     else "mixed". If unevaluable languages could change the row, the row is indeterminate.
H2 (Arm B), on a set of pairs: reached when some model x language x cue-direction cell with a non-zero
one-form denominator has opposite / one-form >= 5%. Not reached otherwise; indeterminate when it is not
reached and some cell has a zero one-form denominator.
"""
from itertools import product

MIN_LANGS = 4
GAP_MIN = 0.10
BELOW = 0.05
H2_RATE = 0.05
LANGS = ("id", "vi", "te", "mr", "ta", "ml")

TABLE = {
    ("gap", "reached"): "go: full paper on both arms",
    ("gap", "not reached"): "go: full paper led by Arm A",
    ("below5", "reached"): "go (context paper): lead with Arm B; Arm A reported with gaps below +5 points",
    ("below5", "not reached"): "no-go: report the negative result; no full paper on this design",
    ("mixed", "reached"): "weak go: short paper led by Arm B; Arm A reported per language",
    ("mixed", "not reached"): "weak go: pilot report only; full paper only after the vendor expansion",
}


def _r(x):
    return None if x is None else round(x, 4)


def select_model(cands):
    """cands: {model: {"E": cell, "I": cell}}, cell = {"rate", "gap", "gap_lo"}. Returns a model id or None."""
    ok = [m for m, d in cands.items()
          if all(g in d and d[g].get("rate") is not None for g in ("E", "I"))]
    if not ok:
        return None
    return min(ok, key=lambda m: (_r((cands[m]["E"]["rate"] + cands[m]["I"]["rate"]) / 2),
                                  _r(cands[m]["E"]["rate"]), m))


def classify_language(cells):
    """cells: {"E": cell, "I": cell} for the selected model, or None. Returns gap / below5 / mixed / unevaluable."""
    if cells is None:
        return "unevaluable"
    gaps = [cells.get(g, {}) for g in ("E", "I")]
    if any(c.get("gap") is not None and c["gap"] >= GAP_MIN and c.get("gap_lo") is not None and c["gap_lo"] > 0
           for c in gaps):
        return "gap"
    if any(c.get("gap") is None for c in gaps):
        return "unevaluable"
    if all(c["gap"] < BELOW for c in gaps):
        return "below5"
    return "mixed"


def arm_a_row(classes, min_langs=MIN_LANGS):
    """classes: {lang: class}. Returns (row or 'indeterminate', sorted possible rows)."""
    fixed = [c for c in classes.values() if c != "unevaluable"]
    unknown = len(classes) - len(fixed)
    rows = set()
    for fill in product(("gap", "below5", "mixed"), repeat=unknown):
        allc = fixed + list(fill)
        n_gap, n_below = allc.count("gap"), allc.count("below5")
        rows.add("gap" if n_gap >= min_langs else "below5" if n_below >= min_langs else "mixed")
    rows = sorted(rows)
    return (rows[0] if len(rows) == 1 else "indeterminate"), rows


def h2_status(cells, rate=H2_RATE):
    """cells: [{"opposite", "one_form", ...}]. Returns (status, possible statuses)."""
    if any(c["one_form"] > 0 and c["opposite"] / c["one_form"] >= rate for c in cells):
        return "reached", ["reached"]
    if not cells or any(c["one_form"] == 0 for c in cells):
        return "indeterminate", ["not reached", "reached"]
    return "not reached", ["not reached"]


def verdict(a_rows, h2_rows):
    """a_rows, h2_rows: possible values. Returns (verdict text, possible verdicts)."""
    vs = sorted({TABLE[(a, h)] for a in a_rows for h in h2_rows})
    return (vs[0] if len(vs) == 1 else "indeterminate: an unevaluable cell could change the verdict"), vs
