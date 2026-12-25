"""Clusivity matching patterns: one source for the gold labels and for scoring system outputs.

Frozen version p4. Native-speaker checks of these patterns (Telugu, Tamil, Marathi, Malayalam) are
recorded in items/native-checks.json. Bump PATTERNS_VERSION on any change.
"""
import re

PATTERNS_VERSION = "p4-2026-12-10"  # p2 Malayalam; p3 Telugu forms from the Telugu check + digit-zero fix; p4 Tamil exclusive: every எங்கள- form and யாம், from the Tamil check (Dec 10)

EN_WE = re.compile(r"\b(we|us|our|ours|ourselves|we're|we've|we'll|we'd)\b", re.I)
MIN_EN_WORDS = 5

_TE, _TA, _DV, _GU, _ML = "ఀ-౿", "஀-௿", "ऀ-ॿ", "઀-૿", "ഀ-ൿ"


def _rx(ps):
    return [re.compile(p, re.I) for p in ps]


# language -> (exclusive patterns, inclusive patterns)
PATTERNS = {
    "id": (_rx([r"\bkami\b"]), _rx([r"\bkita\b"])),
    "ms": (_rx([r"\bkami\b"]), _rx([r"\bkita\b"])),
    "vi": (_rx([r"chúng tôi", r"bọn tôi", r"tụi tôi"]), _rx([r"chúng ta", r"chúng mình"])),
    "te": (_rx([rf"(?<![{_TE}])(మేము|మేం(?![{_TE}])|మా(?![{_TE}])|మాకు|మమ్మల్ని|మాతో|మాది(?![{_TE}]))"]),
           _rx([rf"(?<![{_TE}])(మనం(?![{_TE}])|మనము|మన(?![{_TE}])|మనకు|మనకి|మనల్ని|మనతో|మనలో|మనది(?![{_TE}])|మనమంతా)"])),
    "ta": (_rx([rf"(?<![{_TA}])(நாங்கள்|எங்கள|யாம்(?![{_TA}]))"]),
           _rx([rf"(?<![{_TA}])(நாம்(?![{_TA}])|நம்(?![{_TA}])|நமது|நமக்கு|நம்மை|நம்முடைய|நம்மால்)"])),
    "mr": (_rx([rf"(?<![{_DV}])(आम्ही|आमच|आम्हाला|आम्हांला)"]),
           _rx([rf"(?<![{_DV}])(आपण(?![{_DV}])|आपल|आपणास)"])),
    # Malayalam: exclusive ഞങ്ങൾ and its case forms; inclusive നമ്മൾ, നാം,
    # നമ്മുടെ, നമുക്ക്, നമ്മെ. Checked by a native speaker before the freeze.
    "ml": (_rx([rf"(?<![{_ML}])ഞങ്ങ"]),
           _rx([rf"(?<![{_ML}])(നമ്മ|നാം(?![{_ML}])|നമുക്ക്)"])),
    "gu": (_rx([rf"(?<![{_GU}])(અમે(?![{_GU}])|અમાર|અમને)"]),
           _rx([rf"(?<![{_GU}])(આપણે(?![{_GU}])|આપણ)"])),
}

LANG_NAMES = {"id": "Indonesian", "ms": "Malay", "vi": "Vietnamese", "te": "Telugu",
              "ta": "Tamil", "mr": "Marathi", "gu": "Gujarati", "ml": "Malayalam"}


def classify(lang: str, text: str) -> str:
    """Return 'E' (exclusive only), 'I' (inclusive only), 'both' or 'neither'."""
    ex, inc = PATTERNS[lang]
    if lang == "te":  # some TED translators type the digit zero (U+0C66) for the anusvara (U+0C02)
        text = re.sub(r"(?<=[\u0C15-\u0C39\u0C3E-\u0C4C])\u0C66", "\u0C02", text)
    he = any(p.search(text) for p in ex)
    hi = any(p.search(text) for p in inc)
    if he and hi:
        return "both"
    if he:
        return "E"
    if hi:
        return "I"
    return "neither"


def is_we_sentence(en: str) -> bool:
    return bool(EN_WE.search(en)) and len(en.split()) >= MIN_EN_WORDS
