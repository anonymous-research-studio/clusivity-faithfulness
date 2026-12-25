# Reader sheets

The blank sheets that native-speaker readers received, without answers. No sheet showed model names or
intended readings. Translation sheets showed the translation without its English context; English sheets
showed each two-sentence passage. Identical translations shared one row. The completed judgments are in
`data/judgments/`.

## First-stage workbooks

`workbook-*-instructions.txt` holds each workbook's instruction sheet as sent. The CSV files hold the rows
of each tab (`passages`, `set1`, `additional`). Readers chose a decision from a drop-down list.

## Third stage and post hoc checks

`stage3-telugu-sheet.csv` and `stage3-tamil-sheet.csv` (flagged third-stage outputs) and
`unflagged-telugu-sheet.csv` and `unflagged-tamil-sheet.csv` (post hoc check of unflagged outputs) came with
this instruction:

> For each row, read the translation and say which reading its "we / us / our" form expresses: includes
> listener, excludes listener, both, no such form, or unsure. Judge the form only; there is no context to
> consider. Please do not use AI tools, and tell us if you did.

`stage3-english-sheet.csv` (intended readings of the human-written pairs) came with this instruction:

> Read each two-sentence passage on its own. Does the final sentence include the listener in the speaker's
> group? Choose unclear if both readings are plausible. Flag unnatural wording, missing context and shifts of
> addressee in Notes.
