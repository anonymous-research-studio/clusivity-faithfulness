PY ?= python3
TED_RAW := data/raw/ted2020-v1
LANGS := id vi mr ta te ml

.PHONY: all test ted score numbers figures verify

all: score numbers

test:
	$(PY) -m pytest -q tests

# Download TED2020 v1 from OPUS, verify checksums, unpack, and rebuild the TED items and first-stage requests.
ted:
	mkdir -p $(TED_RAW) data/ted
	while IFS="$$(printf '\t')" read -r url name; do \
	  [ -f "$(TED_RAW)/$$name" ] || curl -fsSL -o "$(TED_RAW)/$$name" "$$url" || exit 1; \
	done < data/ted2020/urls.txt
	cd $(TED_RAW) && shasum -a 256 -c ../../ted2020/SHA256SUMS
	for l in $(LANGS); do \
	  unzip -oq -d data/ted/moses_en-$$l.txt $(TED_RAW)/moses_en-$$l.txt.zip || exit 1; \
	  gunzip -c $(TED_RAW)/xml_en-$$l.xml.gz > data/ted/xml_en-$$l.xml || exit 1; \
	done
	$(PY) -B scripts/01_build_items.py
	$(PY) -B scripts/02_make_requests.py --models claude-sonnet-5-5 claude-opus-5-5 --run rebuild

# Rescore every stage from the saved outputs (needs `make ted` first).
score:
	$(PY) -B scripts/03_score.py --stage main --models claude-sonnet-5-5 claude-opus-5-5 --out results/main
	$(PY) -B scripts/07_secondary.py
	$(PY) -B scripts/08_sensitivity.py
	$(PY) -B scripts/09_stage2_score.py
	$(PY) -B scripts/13_stage3_score.py
	$(PY) -B scripts/14_stage3_extra.py
	$(PY) -B scripts/x_reasoning_score.py

# Regenerate paper/numbers.tex, paper/numbers.md, paper/tables/, paper/figures/data/ and paper/analysis/.
numbers:
	$(PY) -B scripts/06_make_numbers.py

figures:
	$(PY) -B paper/figures/draw.py

verify:
	shasum -a 256 -c protocol/frozen-requests.sha256
	shasum -a 256 -c protocol/frozen-ted-rebuild.sha256
