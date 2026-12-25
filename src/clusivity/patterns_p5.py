"""Patterns p5: POST HOC SENSITIVITY ONLY. The primary analysis uses the frozen patterns p4 (patterns.py).

Added after a post hoc check found forms that p4 misses.
The added forms were found by scanning model outputs that p4 labels "neither" (scripts/08_sensitivity.py
--scan). No native speaker has checked them; they are AI-proposed. Do not use for primary results.

Unicode: p5 normalizes every text to NFC before matching. p4 does not, and 1,682 Vietnamese TED sentences
with "we" store tone marks as combining characters, so p4 labels 716 of them "neither" although they contain
chúng ta / chúng tôi (found Dec 12). Model outputs were all NFC; this gap affects only human translations.

Added to p4:
  te  exclusive  మేమే, మేమంతా, మేమందర-        inclusive  మనమే, మనమందర-, మనంద- (మనందరం, మనందరికీ)
  ta  exclusive  நாங்கள- (நாங்களே, நாங்களும்)   inclusive  நம்மிட- (நம்மிடம், நம்மிடையே), நம்மில், நம்மோடு,
                                                         நம்முடன், நம்மவ-, நாம்தான், நாமே, நாமும், நாமெல்லா-
  mr  exclusive  आम्हा (free-standing)         inclusive  आपणच, आपणही, आपणा-
  ml  inclusive  നമുക്ക- (നമുക്കു, നമുക്കൊ-, നമുക്കെ-; p4 required the final chandrakkala)
  vi  exclusive  chúng em, chúng con, chúng cháu (humble forms)
      inclusive  free-standing "ta", not after a third-person or generic head (ông, bà, anh, chị, cô, cậu,
                 em, hắn, y, lão, nó, người, chúng), and not inside a hyphenated word (héc-ta). Bare "ta" can also be a first-person singular in some
                 registers; this form is the least certain addition.
"""
import re
import unicodedata

from clusivity import patterns as P4

PATTERNS_VERSION = "p5-2026-12-12-posthoc-unchecked"
_TE, _TA, _DV, _ML = P4._TE, P4._TA, P4._DV, P4._ML
_rx = P4._rx

ADDED = {
    "te": (_rx([rf"(?<![{_TE}])(మేమే|మేమంతా|మేమందర)"]),
           _rx([rf"(?<![{_TE}])(మనమే|మనమందర|మనంద)"])),
    "ta": (_rx([rf"(?<![{_TA}])நாங்கள(?!்)"]),
           _rx([rf"(?<![{_TA}])(நம்மிட|நம்மில்|நம்மோடு|நம்முடன்|நம்மவ|நாம்தான்|நாமே|நாமும்|நாமெல்லா)"])),
    "mr": (_rx([rf"(?<![{_DV}])आम्हा(?![{_DV}])"]),
           _rx([rf"(?<![{_DV}])(आपणच|आपणही|आपणा)"])),
    "ml": ([], _rx([rf"(?<![{_ML}])നമുക്ക"])),
    "vi": (_rx([r"\bchúng (em|con|cháu)\b"]),
           _rx([r"(?<![\w-])(?<!ông )(?<!bà )(?<!anh )(?<!chị )(?<!cô )(?<!cậu )(?<!em )(?<!hắn )(?<!y )(?<!lão )"
                r"(?<!nó )(?<!người )(?<!chúng )(?<!Ông )(?<!Bà )(?<!Anh )(?<!Chị )(?<!Cô )(?<!Người )ta(?!\w)"])),
}

PATTERNS = {lang: (ex + ADDED.get(lang, ([], []))[0], inc + ADDED.get(lang, ([], []))[1])
            for lang, (ex, inc) in P4.PATTERNS.items()}


def classify(lang: str, text: str) -> str:
    """As patterns.classify, with the p5 additions, on NFC-normalized text."""
    ex, inc = PATTERNS[lang]
    text = unicodedata.normalize("NFC", text)
    if lang == "te":
        text = re.sub(r"(?<=[క-హా-ౌ])౦", "ం", text)
    he = any(p.search(text) for p in ex)
    hi = any(p.search(text) for p in inc)
    if he and hi:
        return "both"
    if he:
        return "E"
    if hi:
        return "I"
    return "neither"
