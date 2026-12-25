# Who Does “We” Include? Testing Contextual Faithfulness in LLM Translation: Code and Data

This repository contains the code, data and model outputs behind the paper. It reproduces every reported
number, table and figure from the saved model outputs. No API key or network access is needed, except to
download the public TED2020 corpus for the TED baseline.

Many languages mark whether “we” includes the person addressed (clusivity). English does not. The study asks
whether a translator chooses the form that the preceding context requires. It has three parts:

1. **TED baseline.** Sentences from TED2020 in six languages with clusivity (Indonesian, Vietnamese, Marathi,
   Tamil, Telugu, Malayalam), translated by Claude Sonnet 5.5 and Opus 5.5 with three amounts of context and
   compared with the human TED translations.
2. **Context pairs.** Fifty English passage pairs in which one context includes the listener and the other
   excludes them before the same final sentence, translated into Telugu and Tamil (first stage), then by
   GPT-6.2 Sol, Gemini 4 Hydrogen and DeepSeek V4.1 Flash into Telugu, Tamil, Indonesian and Vietnamese
   (second stage).
3. **Human-written pairs.** Twenty further pairs written by a native English speaker, translated by all five
   models into Telugu and Tamil (third stage).

## Contents

| Path | What it holds |
|---|---|
| `items/` | The context pairs, the human-written pairs, the request files sent to the models, and native-speaker check records |
| `resources/settings/` | Model, endpoint and parameter settings for every run |
| `results/study/`, `results/study-stage2/` | Raw model outputs, one record per request, and the token-usage log |
| `results/` (other folders) | Scores computed from the outputs: main stage, sensitivity analyses, second and third stages, reasoning comparison, label checks |
| `data/judgments/` | Native-speaker and workbook judgments, one row per item or output |
| `data/reader-sheets/` | The blank sheets and instructions that readers received |
| `data/prompts/` | The prompt templates |
| `data/ted2020/` | Download list, checksums and file manifest for TED2020 v1 (the TED text itself is not included) |
| `src/clusivity/` | The matching patterns that label each translation inclusive, exclusive, both or neither |
| `scripts/` | Item building, scoring, statistics, and the paper's numbers and tables |
| `paper/` | `numbers.tex` (every value quoted in the text), the generated tables, figure data, figures and the paired analysis |
| `tests/` | Unit tests for the runners, scoring and statistics |
| `DATA.md` | Data card: each file, its fields and its source |
| `PROTOCOL.md` | What was fixed before each stage ran, with checksums that can be verified |

## Requirements

Python 3.10 or newer (the study used 3.13.7). Scoring, statistics and the paper's numbers use the standard
library only. Optional packages are listed in `requirements.txt`: ReportLab to redraw the figures, pytest for
the tests, NumPy for the power simulation, and the Anthropic SDK only to send new requests.

## Reproducing the results

```
make test       # unit tests
make ted        # download TED2020 v1, verify checksums, rebuild the TED items and first-stage requests
make score      # rescore every stage from the saved outputs
make numbers    # regenerate paper/numbers.tex, paper/tables/, figure data and paper/analysis/
make figures    # redraw the figures (ReportLab, XeLaTeX with Lato and a Telugu font)
make verify     # check frozen request files against PROTOCOL.md
```

`make ted` must run before `make score` and `make numbers`, because the TED baseline is scored against items
rebuilt from the corpus. After `make score numbers`, `git status` should report no changes: every regenerated
file matches the committed one byte for byte.

| Paper element | Produced by |
|---|---|
| TED baseline: Section 5.1, Figure 2, Tables 3 and 8–12 | `scripts/03_score.py`, `scripts/07_secondary.py` |
| Context pairs: Sections 5.2–5.3, Figures 3–4, Tables 5, 6, 15 and 20–22 | `scripts/09_stage2_score.py`, `scripts/paired_contexts.py` |
| Reasoning effort: Section 5.4, Figures 5–6, Tables 14 and 16 | `scripts/x_reasoning_score.py`, `scripts/09_stage2_score.py` |
| Label checks: Section 5.5, Appendices D–E, Tables 18–19 | `scripts/08_sensitivity.py`, `results/reviews/`, `data/judgments/` |
| Human-written pairs: Section 5.6, Tables 7 and 17 | `scripts/13_stage3_score.py`, `scripts/14_stage3_extra.py` |
| Every number in the text | `scripts/06_make_numbers.py` writes `paper/numbers.tex`; `paper/numbers.md` gives each value's meaning and source file |

## Sending new requests

`scripts/batchrun.py` (Anthropic Message Batches) and `scripts/orrun.py` (OpenRouter) are the runners that
produced the outputs. They need an API key in the environment and refuse to spend without an explicit cost cap
(`--max-cost` and `--yes`). They are included for transparency; reproducing the paper does not need them.

## Data terms

TED2020 text is not redistributed (TED Talks Usage Policy). The items carry TED talk and line identifiers, and
`make ted` rebuilds the text from the public OPUS release. The code is released under the MIT License
(`LICENSE`); the released data under CC BY 4.0 (`DATA_LICENSE`). Model outputs are included for research
reproducibility.
