# Context pairs at default settings

This analysis reproduces the paired comparisons in Section 5.3 and Appendix F using the saved classifications for 40 English items, five models and two languages. It requires Python 3.10 or newer and the standard library. No network, model credentials or document rendering tools are needed.

## Running the analysis

From the repository root, run

    python3 -B scripts/paired_contexts.py paper/analysis/outcomes.json > reproduced.json
    python3 -B tests/test_paired_contexts.py
    python3 -c "import json as j; assert j.load(open('reproduced.json')) == j.load(open('paper/analysis/paired-results.json'))"

The test suite uses direct enumeration on small examples and a separate algorithm based on multiplicities to verify the complete probability distributions for all three shuffles.

`make numbers` regenerates the JSON files here from the scored outputs. The commands above start from those classifications and do not rescore raw translations.

## Data and eligibility

Each item in outcomes.json lists its opening construction and exclusive context type. Each model has a two-element list for te (Telugu) and ta (Tamil), ordered by intended inclusive then exclusive reading. The labels same and opposite compare the detected reading to the intended reading. Both and neither are ineligible. One unpaired DeepSeek contradiction in Telugu counts toward the translation rate alone. The primary analysis uses the automatic scores.

Each English pair received one independent judgment from a native English speaker covering both passages. The original_unclear field identifies the four pairs in which the intended exclusion was unclear. The astra_unclear field records the separate assessment by GPT 6.3 Astra. Human checks of Astra’s labels supplied no second independent rating. The wording_note field identifies the five retained items discussed in Appendix D.

Each of the 39 flagged Tamil outputs received one independent native-speaker judgment. All pronoun readings were confirmed. Identical text shared a workbook entry, giving 33 distinct translations. The wider Tamil workbook rescoring in Table 18 goes beyond the confirmed human coverage. The workbook judgments are in data/judgments/.

## Interpretation

In 375 comparisons with clear readings in both contexts, 286 switched correctly, 61 stayed exclusive and 28 stayed inclusive. None reversed both readings. The counts are comparisons within a model and language. A single wrong reading necessarily means the two outputs agree. Twenty-four English items had repeated errors, always in one direction within each item.

The permutation analysis holds the inclusive side fixed and reassigns the entire ten-outcome exclusive side within each eligibility group. It assumes those profiles are exchangeable conditional on the inclusive results and group. The second and third analyses restrict exchange further by matching the opening construction and then the type of exclusion. These related sensitivity checks are post hoc. The lower tail was chosen after observing zero reversals. The statistic tests double reversals within a model and language. It does not test the separate observation of agreement across models or establish a causal mechanism.

The excluding_unclear entry repeats all three permutations without the passages each English workbook marked unclear: four in the native-speaker judgments and two in Astra’s annotations. It also counts sentences with repeated errors in each subset. These subsets were chosen after the results, so they are exploratory as well.

The JSON reports the exact lower-tail fraction and the integer weights for the complete distribution. Divide each weight by assignments for its probability. Assignments omit the constant factorial for unused zero-error profiles in each group. The central range uses the 2.5th and 97.5th percentiles. The 7.2% bound concerns English items with any detected error under an independent binomial sampling assumption.
