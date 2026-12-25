"""build/check for the exploratory reasoning test (runs/2026-12-11-reasoning): the frozen project.build, with
effort and max_tokens taken from the item (the only differences from the main stage). Prompts, model ids and
the check are the main stage's, unchanged."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project  # noqa: E402

check = project.check


def build(item):
    body = project.build(item)
    body["output_config"] = {"effort": item["effort"]}
    body["max_tokens"] = item["max_tokens"]
    return body
