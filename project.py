"""build(item) and check(item, text) for scripts/runlib.py (Anthropic Messages).

Every request item carries its full prompt text, written by scripts/02_make_requests.py, so the
frozen items file is the exact text sent. This module only wraps it in a Messages body.

Settings that the current Claude models reject or fix (Anthropic API documentation, November 2026):
- no temperature/top_p/top_k on any current model (400), so PREREG's "temperature 0 where allowed"
  cannot apply to Claude; one sample per item at the model's own sampling;
- effort is each model's own default, sent explicitly so a later default change cannot alter it
  (fixed after a low-effort shakedown run): Opus 5.5 "medium", Sonnet 5.5 "high";
  adaptive thinking on both (Opus 5.5 cannot disable it); thinking tokens are billed as output
  and count toward max_tokens, so max_tokens is 8192 to avoid cutting a reply off;
- no server-side refusal fallbacks: a reply from another model would not measure the approved one.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from clusivity.patterns import classify  # noqa: E402

PROMPT_VERSION = "t2-2026-12-10"
MAX_TOKENS = 8192
EFFORT = {"claude-opus-5-5": "medium", "claude-sonnet-5-5": "high"}


def build(item):
    return {
        "model": item["model"],
        "max_tokens": MAX_TOKENS,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": EFFORT[item["model"]]},
        "messages": [{"role": "user", "content": item["prompt"]}],
    }


def check(item, text):
    """Return the translation and its clusivity label. Raise ValueError only for a reply that is
    not a translation of the one marked sentence (empty replies are caught by the runner)."""
    out = text.strip()
    if ">>>" in out or "<<<" in out:
        raise ValueError("reply repeats the markers")
    if len(out) > 6 * len(item["source"]) + 300:
        raise ValueError("reply much longer than the source; probably translated the context")
    return {"translation": out, "label": classify(item["lang"], out), "gold": item["gold"]}
