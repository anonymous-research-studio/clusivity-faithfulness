"""Cross-check the exact post hoc distribution and the released scoring matrix."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from math import factorial
from pathlib import Path
import json
import sys
import unittest

HERE = Path(__file__).resolve().parent
if (HERE / 'outcomes.json').exists():
    DATA = HERE
    sys.path.insert(0, str(HERE))
else:
    DATA = HERE.parent / 'paper' / 'analysis'
    sys.path.insert(0, str(HERE.parent / 'scripts'))
from paired_contexts import exact_counts, analyze, permutation


def probabilities(d):
    return {t: Fraction(v, sum(d.values())) for t, v in d.items()}


def independent_counts(group):
    """Second algorithm. Fill ALL slots using multiplicities of equal columns."""
    columns, weights = zip(*Counter(excl for inc, excl in group).items())

    @lru_cache(None)
    def count(remaining):
        if not sum(remaining):
            return {0: 1}
        left = group[len(group) - sum(remaining)][0]
        dist = Counter()
        for i, w in enumerate(remaining):
            if not w:
                continue
            increment = len(left.intersection(columns[i]))
            rest = remaining[:i] + (w-1,) + remaining[i+1:]
            for n, k in count(rest).items():
                dist[n+increment] += w*k
        return dist
    d = count(weights)
    assert sum(d.values()) == factorial(len(group))
    return d


def second_algorithm(data, items, scheme):
    """Exact distribution for the given items, built with independent_counts."""
    groups = defaultdict(list)
    for vals in items.values():
        eligible, a, b = [], set(), set()
        for m in data['models']:
            for lang in ('te','ta'):
                inc,exc = vals['labels'][m][lang]
                flags = [x in ('same','opposite') for x in (inc,exc)]
                eligible.extend(flags)
                if all(flags):
                    if inc=='opposite':
                        a.add((m,lang))
                    if exc=='opposite':
                        b.add((m,lang))
        if scheme != 'eligibility':
            eligible.append(vals['you_and_i'])
        if scheme == 'both_types':
            eligible.append(vals['exclusion'])
        groups[tuple(eligible)].append((a, frozenset(b)))
    pooled = {0:1}
    for g in groups.values():
        d = independent_counts(g)
        product = Counter()
        for x,v in d.items():
            for y,w in pooled.items():
                product[x+y] += v*w
        pooled = product
    return probabilities(pooled)

class TestPairedContexts(unittest.TestCase):
    def test_exhaustive(self):
        for left, right in [([3], [1]), ([0,1], [0,0]), ([1,2,3], [1,1,2]),
                            ([0,1,2,5,3,7], [0,0,4,5,2,5])]:
            direct = Counter(sum((a & b).bit_count() for a,b in zip(left,perm))
                             for perm in permutations(right))
            self.assertEqual(probabilities(direct), probabilities(exact_counts(left,right)))

    def test_grouping(self):
        # Separate shuffles give no overlaps. Unrestricted shuffles sometimes do.
        groups = {1:[(1,2),(1,2)], 2:[(2,1),(2,1)]}
        self.assertEqual(permutation(groups)['counts'], {'0': 2*2})
        self.assertEqual(permutation({0:groups[1]+groups[2]})['exact_tail'], '1/6')

    def test_release(self):
        data = json.loads((DATA/'outcomes.json').read_text())
        result = analyze(data)
        self.assertEqual(result, json.loads((DATA/'paired-results.json').read_text()))
        self.assertEqual(result['totals'], dict(switch=286, exclusive=61, inclusive=28, reversal=0,
                                              ineligible=25, explicit_items=33, other_items=7, no_failure_items=8))
        self.assertEqual([result['directions']['any'][k] for k in
                          ('singleton','repeated','multiple_models','both_languages','both_criteria',
                           'same_model_both','multiple_bilingual_models')], [8,24,19,21,16,20,10])
        inclusive = {p for p,c in result['items'].items() if c.get('inclusive')}
        self.assertEqual(inclusive, {'P12','P15','P17','P28','P36','P42','P50'})
        disputed = [p for p in inclusive if data['items'][p]['original_unclear']]
        self.assertEqual(set(disputed), {'P12','P17','P36'})
        self.assertEqual(sum(result['items'][p]['inclusive'] for p in disputed), 10)

    def test_full_distribution_against_second_algorithm(self):
        data = json.loads((DATA/'outcomes.json').read_text())
        results = analyze(data)
        for scheme, expected in results['permutations'].items():
            self.assertEqual(second_algorithm(data, data['items'], scheme),
                             probabilities({int(k):v for k,v in expected['counts'].items()}))
        for name, flag in (('original','original_unclear'), ('astra','astra_unclear')):
            keep = {p:v for p,v in data['items'].items() if not v[flag]}
            for scheme, expected in results['excluding_unclear'][name]['permutations'].items():
                self.assertEqual(second_algorithm(data, keep, scheme),
                                 probabilities({int(k):v for k,v in expected['counts'].items()}))

    def test_excluding_unclear(self):
        sub = analyze(json.loads((DATA/'outcomes.json').read_text()))['excluding_unclear']
        self.assertEqual(sub['original']['excluded'], ['P12','P17','P36','P48'])
        self.assertEqual(sub['astra']['excluded'], ['P17','P36'])
        self.assertEqual(sub['original']['totals'], dict(switch=257, exclusive=60, inclusive=18, reversal=0))
        self.assertEqual(sub['astra']['totals'], dict(switch=275, exclusive=61, inclusive=19, reversal=0))
        for s in sub.values():
            self.assertEqual((s['repeated'], s['repeated_one_way']), (22, 22))
            self.assertEqual(s['permutations']['eligibility']['observed'], 0)

if __name__ == '__main__':
    unittest.main()
