"""Known-answer tests for the post hoc sensitivity code (patterns p5 and the last-draft rule)."""
import importlib.util
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from clusivity import patterns as P4  # noqa: E402
from clusivity import patterns_p5 as P5  # noqa: E402

spec = importlib.util.spec_from_file_location("sens", ROOT / "scripts/08_sensitivity.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def test_p4_unchanged_by_p5_import():
    assert P4.PATTERNS_VERSION == "p4-2026-12-10"
    assert P4.classify("ta", "நம்மிடம் நாற்காலிகள் இல்லை.") == "neither"


def test_tamil_forms():
    assert P5.classify("ta", "நம்மிடம் நாற்காலிகள் இல்லை.") == "I"
    assert P5.classify("ta", "நாங்களே செய்தோம்.") == "E"
    assert P5.classify("ta", "நம்புகிறோம்.") == "neither"  # 'we believe': a verb, not a pronoun


def test_other_indian_forms():
    assert P5.classify("te", "మేమే చేశాము.") == "E"
    assert P5.classify("te", "మనందరికీ తెలుసు.") == "I"
    assert P5.classify("mr", "आपणच ठरवू.") == "I"
    assert P5.classify("ml", "നമുക്കു പോകാം.") == "I"


def test_vietnamese_nfc_and_ta():
    nfd = unicodedata.normalize("NFD", "Chúng ta đi thôi.")
    assert P4.classify("vi", nfd) == "neither"  # the p4 gap
    assert P5.classify("vi", nfd) == "I"
    assert P5.classify("vi", "Khi ta cần, ta làm.") == "I"
    assert P5.classify("vi", "Người ta tin rằng vậy.") == "neither"
    assert P5.classify("vi", "Anh ta đến muộn.") == "neither"
    assert P5.classify("vi", "trên hơn 1.000 héc-ta đất") == "neither"
    assert P5.classify("vi", "Chúng em được dạy.") == "E"


def test_last_draft():
    t = "நாம் சாவிகளைத் தொலைத்துவிட்டோம்.\n\nWait—let me give a cleaner version:\n\nநாங்கள் சாவிகளைத் தொலைத்துவிட்டோம்."
    text, flagged = S.last_draft("ta", t)
    assert flagged and text.startswith("நாங்கள்")
    t = "மேற்கொண்டு நாற்காலிகள் இல்லை.\nLet me refine: \"நம்மிடம் இனி நாற்காலிகள் இல்லை.\""
    text, flagged = S.last_draft("ta", t)
    assert flagged and text.startswith("நம்மிடம்")
    t = "MS: Dan kami meminta.\nKoreksi: terjemahan yang benar adalah sebagai berikut.\nMS: Lalu kami meminta."
    text, flagged = S.last_draft("id", t)
    assert flagged and text == "MS: Lalu kami meminta."
    assert S.last_draft("te", "మేము వెళ్తాము.") == ("మేము వెళ్తాము.", False)
    assert S.last_draft("ta", ":\nகாரணம் நாம் தான்.") == (":\nகாரணம் நாம் தான்.", False)


# ---- Stage 2 analysis (scripts/09_stage2_score.py): known answers ----
_spec2 = importlib.util.spec_from_file_location("s2", ROOT / "scripts/09_stage2_score.py")
S2 = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(S2)


def test_clopper_pearson_matches_stage1_value():
    lo, hi = S2.clopper_pearson(35, 154)
    assert abs(lo - 0.1637) < 0.0005 and 0.29 < hi < 0.31
    assert S2.clopper_pearson(0, 154)[0] == 0.0


def test_sign_test_matches_stage1_mcnemar():
    assert abs(S2.sign_test(7, 3) - 0.34375) < 1e-9      # Sonnet repeat vs main, Stage 1 report p = 0.3438
    assert abs(S2.sign_test(11, 0) - 0.0009765625) < 1e-12  # Opus low vs medium, p = 0.000977
    assert S2.sign_test(0, 0) == 1.0


def test_holm_steps_down():
    r = S2.holm({"a": 0.001, "b": 0.02, "c": 0.04})
    assert r == {"a": True, "b": True, "c": True}
    r = S2.holm({"a": 0.001, "b": 0.03, "c": 0.04})
    assert r == {"a": True, "b": False, "c": False}


def test_r4_pairs_counts_only_items_one_form_in_both():
    low = {1: ("P11", "I", "te", "opposite"), 2: ("P11", "E", "te", "same"), 3: ("P12", "I", "ta", "neither")}
    on = {1: ("P11", "I", "te", "same"), 2: ("P11", "E", "te", "same"), 3: ("P12", "I", "ta", "opposite")}
    r = S2.r4_pairs(low, on)
    assert r["pairs_pos"] == 1 and r["pairs_neg"] == 0 and r["nonzero"] == 1
