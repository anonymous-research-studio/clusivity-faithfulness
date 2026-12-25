"""Post hoc analyses of paired translations. Python 3.10+, standard library only.

Run python3 paired_contexts.py outcomes.json > reproduced.json to recompute from
anonymous classifications. The main paper generator exports outcomes.json from
the saved model responses. No translations or reviewer identities are needed.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from math import perm
from pathlib import Path
import json
import sys

ELIGIBLE = {"same", "opposite"}
EXPECTED = ELIGIBLE | {"both", "neither"}
OUTCOME = {(0, 0): "switch", (1, 0): "exclusive", (0, 1): "inclusive", (1, 1): "reversal"}


def exact_counts(left, right):
    """Count labelled injections of the nonzero right profiles into left slots.

    An all-zero right profile cannot change the statistic. Every injection has
    (n-k)! completions to permutations of all n labelled profiles, so dropping
    that constant cancels exactly. Equal nonzero masks still have distinct IDs.
    """
    n = len(left)
    assert n == len(right)
    active = [x for x in right if x]
    k = len(active)
    full = (1 << k) - 1
    # State: subset already assigned, number of reversals so far.
    states = Counter({(0, 0): 1})
    for i, mask in enumerate(left):
        new = Counter()
        for (used, score), count in states.items():
            if k - used.bit_count() < n - i:  # leave this slot for a zero profile
                new[used, score] += count
            for j, candidate in enumerate(active):
                bit = 1 << j
                if not used & bit:
                    new[used | bit, score + (mask & candidate).bit_count()] += count
        states = new
    dist = {score: count for (used, score), count in states.items() if used == full}
    assert sum(dist.values()) == perm(n, k)
    assert n * sum(t * c for t, c in dist.items()) == sum(dist.values()) * sum(
        (a & b).bit_count() for a in left for b in active)
    return dist


def permutation(groups):
    """Permute exclusive-context profiles within fixed eligibility strata."""
    total = Counter({0: 1})
    observed = variable = 0
    for group in groups.values():
        observed += sum((x & y).bit_count() for x, y in group)
        counts = exact_counts(*zip(*group))
        if len(counts) > 1:
            variable += len(group)
        combined = Counter()
        for a, x in total.items():
            for b, y in counts.items():
                combined[a + b] += x * y
        total = combined
    den = sum(total.values())
    tail = sum(c for t, c in total.items() if t <= observed)
    mean = Fraction(sum(t*c for t, c in total.items()), den)
    def quantile(k):
        cumulative = 0
        for t in sorted(total):
            cumulative += total[t]
            if cumulative * 40 >= k * den:
                return t
    return dict(observed=observed, expected=float(mean), expected_fraction=str(mean),
                low=quantile(1), high=quantile(39), lower_tail=tail/den,
                exact_tail=str(Fraction(tail, den)), varying_items=variable,
                group_sizes=sorted(map(len, groups.values()), reverse=True),
                assignments=den, counts={str(t): total[t] for t in sorted(total)})


def excluding_unclear(data):
    """Repeat the permutations without the items each English workbook marked unclear."""
    out = {}
    for name, flag in (("original", "original_unclear"), ("astra", "astra_unclear")):
        keep = {p: row for p, row in data["items"].items() if not row[flag]}
        schemes = {key: defaultdict(list) for key in ("eligibility", "opening", "both_types")}
        totals = Counter({k: 0 for k in OUTCOME.values()})
        repeated = one_way = 0
        for row in keep.values():
            left = right = 0
            eligible = []
            errors = Counter(exclusive=0, inclusive=0)
            for m, model in enumerate(data["models"]):
                for l, lang in enumerate(("te", "ta")):
                    labels = row["labels"][model][lang]
                    flags = [y in ELIGIBLE for y in labels]
                    eligible.extend(flags)
                    if all(flags):
                        a, b = (int(y == "opposite") for y in labels)
                        totals[OUTCOME[a, b]] += 1
                        left |= a << (2*m + l)
                        right |= b << (2*m + l)
                        errors["exclusive"] += a
                        errors["inclusive"] += b
            mask = tuple(eligible)
            for scheme, key in (("eligibility", mask), ("opening", (mask, row["you_and_i"])),
                                ("both_types", (mask, row["you_and_i"], row["exclusion"]))):
                schemes[scheme][key].append((left, right))
            if sum(errors.values()) > 1:
                repeated += 1
                one_way += min(errors.values()) == 0
        out[name] = dict(excluded=sorted(set(data["items"]) - set(keep)), pairs=len(keep),
                         totals=dict(totals), repeated=repeated, repeated_one_way=one_way,
                         permutations={k: permutation(v) for k, v in schemes.items()})
    return out


def analyze(data):
    models = data["models"]
    items = data["items"]
    assert len(set(models)) == len(models) == 5 and len(items) == 40
    totals = Counter()
    by_model = {}
    directions = defaultdict(Counter)
    item_details = {}
    schemes = {key: defaultdict(list) for key in ("eligibility", "opening", "both_types")}
    for model in models:
        by_model[model] = dict(all=Counter(), te=Counter(), ta=Counter(),
                               explicit=Counter(), other=Counter())
    for pair, row in items.items():
        left = right = 0
        eligible = []
        failures = defaultdict(list)
        construction = "explicit" if row["you_and_i"] else "other"
        for m, model in enumerate(models):
            for l, lang in enumerate(("te", "ta")):
                labels = row["labels"][model][lang]  # intended inclusive, then exclusive
                assert len(labels) == 2 and set(labels) <= EXPECTED
                flags = [y in ELIGIBLE for y in labels]
                eligible.extend(flags)
                if not all(flags):
                    state = "ineligible"
                else:
                    a, b = (int(y == "opposite") for y in labels)
                    state = OUTCOME[a, b]
                    left |= a << (2*m + l)
                    right |= b << (2*m + l)
                    if state != "switch":
                        failures[state].append((model, lang))
                totals[state] += 1
                for cat in ("all", construction, lang):
                    by_model[model][cat][state] += 1
        mask = tuple(eligible)
        for name, key in (("eligibility", mask), ("opening", (mask, row["you_and_i"])),
                          ("both_types", (mask, row["you_and_i"], row["exclusion"]))):
            schemes[name][key].append((left, right))

        # Each unit here is an English item, even when several systems fail.
        item_details[pair] = {k: len(v) for k, v in failures.items()}
        for state, cells in failures.items():
            per_model = Counter(model for model, lang in cells)
            multi = len(per_model) >= 2
            bilingual = len({lang for model, lang in cells}) == 2
            replicated = sum(n == 2 for n in per_model.values())
            for key in (state, "any"):
                directions[key].update(dict(items=1, failures=len(cells), singleton=len(cells)==1,
                    repeated=len(cells)>1, multiple_models=multi, both_languages=bilingual,
                    both_criteria=multi and bilingual, same_model_both=replicated>=1,
                    multiple_bilingual_models=replicated>=2,
                    unclear_items=row["original_unclear"], unclear_errors=len(cells)*row["original_unclear"],
                    astra_items=row["astra_unclear"], astra_errors=len(cells)*row["astra_unclear"],
                    questioned_wording=row["wording_note"]))
    # The manuscript describes the observed disjoint directions. Fail visibly
    # if any rescoring invalidates this, rather than double-counting an item.
    assert not totals["reversal"] and all(len(x) <= 1 for x in item_details.values())
    for cat in by_model.values():
        for c in cat.values():
            for key in (*OUTCOME.values(), "ineligible"):
                c.setdefault(key, 0)
            c["eligible"] = sum(c[k] for k in OUTCOME.values())
    totals["reversal"] += 0
    totals["no_failure_items"] = sum(not v for v in item_details.values())
    totals["explicit_items"] = sum(row["you_and_i"] for row in items.values())
    totals["other_items"] = len(items)-totals["explicit_items"]
    return dict(totals=totals, by_model=by_model, directions=dict(directions), items=item_details,
                permutations={k: permutation(v) for k,v in schemes.items()},
                excluding_unclear=excluding_unclear(data),
                zero_pair_upper=1 - 0.05**(1/len(items)))


def encode(x):
    return json.dumps(x, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    print(encode(analyze(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))), end="")
