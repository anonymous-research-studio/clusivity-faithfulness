# TED2020 v1 inputs

The TED baseline uses OPUS TED2020 v1 (Reimers and Gurevych, 2020; https://opus.nlpl.eu/TED2020/corpus/version/TED2020),
downloaded on 2026-12-10. TED text is not redistributed here (TED Talks Usage Policy).

- `urls.txt`: the twelve files the study reads, with the name each is saved under.
- `SHA256SUMS`: their checksums. A fresh download matches them.
- `DATA-MANIFEST.tsv`: checksums of every downloaded and unpacked file in the original study, for a file-by-file
  comparison.

`make ted` downloads the files to `data/raw/ted2020-v1/`, verifies them, unpacks them to `data/ted/`, and runs
`scripts/01_build_items.py` (TED items) and `scripts/02_make_requests.py` (first-stage requests). The rebuilt
item and request files match the frozen checksums in `protocol/frozen-ted-rebuild.sha256`.
