# Protocol and frozen inputs

Each stage was specified before it ran. At that point a script fingerprinted (SHA-256) the stage's protocol
document, items, request files, model settings, scoring patterns and code, and recorded the time. Requests
were sent only after the record was written. The first output time in each stage can be read from the `at`
field of the records in `results/study*/`.

| Stage | Frozen (UTC) | First main-run output (UTC) | What it covers in the paper |
|---|---|---|---|
| First stage: TED baseline and context pairs, Claude Sonnet 5.5 and Opus 5.5 | 2026-12-11 05:35 | 2026-12-11 05:39 | Hypotheses H1–H4, scoring patterns p4, decision rule, prompts (Sections 4–5.3, Appendices A–B) |
| Second stage: GPT-6.2 Sol, Gemini 4 Hydrogen, DeepSeek V4.1 Flash; Indonesian and Vietnamese | 2026-12-12 20:11 | 2026-12-12 22:52 | Models, endpoints, conditions and the reasoning test (Sections 5.2–5.4, Appendix C) |
| Third stage: 20 human-written pairs, all five models | 2026-12-21 15:08 | 2026-12-21 15:13 | Items, settings, scoring and eligibility rule (Section 5.6) |
| English reading check, post hoc | 2026-12-22 14:51 | – | Blind sheet, key and scoring rule (Section 5.6, Appendix D) |
| Unflagged-output check, post hoc | 2026-12-22 14:57 | – | Blind sheets and key (Section 5.5, Appendix D) |

The exploratory reasoning comparison for the Claude models (Section 5.4) and the analyses the paper marks
post hoc were not covered by a freeze. Scripts and result files label them as exploratory or post hoc. In code
comments, `PREREG` refers to the study's preregistration document.

The second-stage protocol also named Mistral Large 4. It was excluded after its canary run and before any
pilot or main run: at its default setting it spent its whole output allowance (8,192 tokens) on reasoning without
returning a translation, and its only endpoint rejected requests with reasoning turned off. Its settings and
request files are kept for completeness. No result uses it.

## Verifying the frozen request files

The request files fix exactly what each model received. The 37 second- and third-stage request files in this
repository are byte-identical to the frozen ones:

```
shasum -a 256 -c protocol/frozen-requests.sha256
```

The first-stage TED items and request files contain TED text, so they are not included. `make ted` rebuilds
them from the public corpus, and the rebuilt files match the frozen checksums:

```
make ted && shasum -a 256 -c protocol/frozen-ted-rebuild.sha256
```

`make verify` runs both checks. The released copies of code, settings and check records differ from the
fingerprinted originals only in comments, provenance notes and file locations, which were edited for
anonymized review. The two checks above show that those edits leave the requests unchanged.
