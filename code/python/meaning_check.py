import os
import re
import spacy
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Prioritize local offline nltk_data
_POSSIBLE_NLTK_PATHS = [
    os.path.abspath("nltk_data"),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "nltk_data")),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nltk_data")),
]
for _p in _POSSIBLE_NLTK_PATHS:
    if os.path.exists(_p) and _p not in nltk.data.path:
        nltk.data.path.insert(0, _p)

try:
    vader_analyzer = SentimentIntensityAnalyzer()
except Exception:
    vader_analyzer = None

try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    nlp = None


class NumericCategory(str, Enum):
    CARDINAL = "cardinal"
    PERCENTAGE = "percentage"
    CURRENCY = "currency"
    ORDINAL = "ordinal"


class NumericItem:
    """Represents an extracted numeric, percentage, currency, or ordinal value with normalized float value."""

    def __init__(
        self,
        val: float,
        category: NumericCategory = NumericCategory.CARDINAL,
        unit: Optional[str] = None,
        raw: str = "",
        is_pct: bool = False,
    ):
        self.val = val
        self.category = category
        self.unit = unit
        self.raw = raw
        self.is_pct = is_pct or (category == NumericCategory.PERCENTAGE)

    def __repr__(self) -> str:
        return f"{self.category.value}:{self.raw} (val={self.val}, unit={self.unit}, is_pct={self.is_pct})"


def are_numeric_items_compatible(item_a: NumericItem, item_b: NumericItem) -> bool:
    """
    Checks if two numeric items are semantically compatible:
    - Same category (currency != cardinal != percentage != ordinal).
    - If currency: same currency unit (USD == USD, but USD != EUR).
    - Same numeric value within float tolerance.
    """
    if item_a.category != item_b.category:
        return False
    if item_a.category == NumericCategory.CURRENCY and item_a.unit != item_b.unit:
        return False
    return abs(item_a.val - item_b.val) < 1e-6


def _format_numeric_str(
    val: float,
    category: NumericCategory = NumericCategory.CARDINAL,
    unit: Optional[str] = None,
) -> str:
    """Formats float value into clean human-readable representation."""
    if val.is_integer():
        s = str(int(val))
    else:
        s = f"{val:g}"

    if category == NumericCategory.PERCENTAGE:
        return f"{s}%"
    elif category == NumericCategory.CURRENCY:
        sym = "$" if unit == "USD" else ("€" if unit == "EUR" else ("£" if unit == "GBP" else ("¥" if unit == "JPY" else ("₹" if unit == "INR" else f"{unit} "))))
        return f"{sym}{s}"
    elif category == NumericCategory.ORDINAL:
        last_digit = int(val) % 10
        last_two = int(val) % 100
        if last_two in (11, 12, 13):
            suf = "th"
        elif last_digit == 1:
            suf = "st"
        elif last_digit == 2:
            suf = "nd"
        elif last_digit == 3:
            suf = "rd"
        else:
            suf = "th"
        return f"{s}{suf}"
    return s


CURRENCY_SYMBOLS = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "₹": "INR",
}

CURRENCY_WORDS = {
    "dollar": "USD",
    "dollars": "USD",
    "usd": "USD",
    "euro": "EUR",
    "euros": "EUR",
    "eur": "EUR",
    "pound": "GBP",
    "pounds": "GBP",
    "gbp": "GBP",
    "yen": "JPY",
    "jpy": "JPY",
    "rupee": "INR",
    "rupees": "INR",
    "inr": "INR",
    "franc": "CHF",
    "francs": "CHF",
    "chf": "CHF",
    "swiss franc": "CHF",
    "swiss francs": "CHF",
    "cad": "CAD",
    "aud": "AUD",
    "yuan": "CNY",
    "cny": "CNY",
}

SCALE_MULTIPLIERS = {
    "k": 1_000,
    "thousand": 1_000,
    "m": 1_000_000,
    "million": 1_000_000,
    "b": 1_000_000_000,
    "billion": 1_000_000_000,
    "t": 1_000_000_000_000,
    "trillion": 1_000_000_000_000,
}

WORD_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
WORD_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
WORD_SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}
WORD_TO_NUM = {**WORD_ONES, **WORD_TENS, **WORD_SCALES}

ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20,
    "thirtieth": 30, "fortieth": 40, "fiftieth": 50, "sixtieth": 60, "seventieth": 70,
    "eightieth": 80, "ninetieth": 90, "hundredth": 100, "thousandth": 1000, "millionth": 1000000,
}

WORD_NUM_PARTS = list(WORD_TO_NUM.keys())
WORD_ORD_PARTS = list(ORDINAL_WORDS.keys())
_ALL_CARD_RE = "|".join(WORD_NUM_PARTS)
_ALL_ORD_RE = "|".join(WORD_ORD_PARTS)
_CURR_WORDS_RE = r"(?:dollars?|usd|euros?|eur|pounds?|gbp|yen|jpy|rupees?|inr|francs?|chf|swiss\s+francs?|cad|aud|yuan|cny)"

WORD_CURRENCY_RE = re.compile(
    rf"\b((?:(?:{_ALL_CARD_RE})(?:[- ](?:and[- ])?)?)*(?:{_ALL_CARD_RE}))\s*({_CURR_WORDS_RE})\b",
    re.IGNORECASE,
)
WORD_PCT_RE = re.compile(
    rf"\b((?:(?:{_ALL_CARD_RE})(?:[- ](?:and[- ])?)?)*(?:{_ALL_CARD_RE}))\s*(?:%|percent|percentage|per\s+cent)\b",
    re.IGNORECASE,
)
WORD_ORD_RE = re.compile(
    rf"\b((?:(?:(?:{_ALL_CARD_RE})[- ]+)*(?:{_ALL_ORD_RE})))\b",
    re.IGNORECASE,
)
WORD_CARD_RE = re.compile(
    rf"\b((?:(?:{_ALL_CARD_RE})(?:[- ](?:and[- ])?)?)*(?:{_ALL_CARD_RE}))\b",
    re.IGNORECASE,
)

PRONOUN_ONE_PRECEDING = {
    "no", "each", "this", "that", "the", "every", "which", "someone", "anyone", "everyone"
}
PRONOUN_ONE_FOLLOWING = {"of", "another", "day", "time", "who", "whom"}

CLAUSAL_NEGATION_PATTERNS = [
    r"\b(?:not|never|neither|nor|none|nobody|nothing|nowhere)\b",
    r"\bno\b(?!\.)",
    r"\b(?:cannot|can\'t|cant|won\'t|wont|isn\'t|isnt|aren\'t|arent|wasn\'t|wasnt|weren\'t|werent|don\'t|dont|doesn\'t|doesnt|didn\'t|didnt|hasn\'t|hasnt|haven\'t|havent|hadn\'t|hadnt|shouldn\'t|shouldnt|couldn\'t|couldnt|wouldn\'t|wouldnt)\b",
    r"\b(?:fails?|failed|failing)\s+to\b",
    r"\bunable\s+to\b",
]

NAMED_ENTITY_LABELS = {
    "PERSON", "ORG", "GPE", "LOC", "FAC", "PRODUCT", "EVENT", "LAW", "NORP",
    "DATE", "TIME", "MONEY"
}

ALIAS_CLUSTERS = [
    {"united states", "us", "u.s.", "usa", "u.s.a.", "america", "united states of america"},
    {"united kingdom", "uk", "u.k.", "britain", "great britain"},
    {"united nations", "un", "u.n."},
    {"world health organization", "who", "w.h.o."},
    {"food and drug administration", "fda", "f.d.a."},
    {"centers for disease control", "cdc", "c.d.c.", "centers for disease control and prevention"},
    {"environmental protection agency", "epa", "e.p.a."},
    {"national aeronautics and space administration", "nasa", "n.a.s.a."},
    {"artificial intelligence", "ai", "a.i."},
    {"natural language processing", "nlp", "n.l.p."},
    {"machine learning", "ml", "m.l."},
    {"european union", "eu", "e.u."},
]

ENTITY_ALIASES: Dict[str, Set[str]] = {}
for cluster in ALIAS_CLUSTERS:
    for member in cluster:
        ENTITY_ALIASES[member] = cluster - {member}

AMBIGUOUS_SHORT_ACRONYMS = {"who", "us", "ai", "un", "eu", "ml", "it", "in", "no", "am"}

ENTITY_STOP_WORDS = {
    "the", "a", "an", "of", "and", "in", "on", "at", "for", "to", "by", "with", "from",
    "dr", "dr.", "mr", "mr.", "ms", "ms.", "mrs", "mrs.", "prof", "prof.",
    "president", "senator", "governor", "judge", "chancellor", "sir", "chairman",
    "department", "organization", "agency", "company", "corp", "corp.", "corporation",
    "inc", "inc.", "ltd", "ltd.", "llc", "gmbh", "co", "co.", "limited", "incorporated",
    # Directional / modifier / generic tokens that must NOT match as lone sub-tokens
    "new", "south", "north", "east", "west", "central", "middle", "upper", "lower",
    "san", "los", "las", "el", "la", "st", "st.", "saint", "mount", "mt", "mt.",
    "city", "state", "national", "international", "general", "united", "global",
    "computer", "system", "systems", "group", "association", "institute", "society",
    "center", "centre", "board", "commission", "committee", "club", "team", "park",
}

TEMPORAL_DESCRIPTIVE_WORDS = {
    "morning", "afternoon", "evening", "night", "day", "week", "month", "year",
    "rainy", "sunny", "early", "late", "tuesday", "monday", "wednesday", "thursday",
    "friday", "saturday", "sunday", "yesterday", "tomorrow", "today"
}

CORPORATE_SUFFIX_PATTERN = (
    r"\b(?:inc\.?|corp\.?|llc|ltd\.?|gmbh|co\.?|corporation|company|limited|incorporated)\b"
)
HONORIFIC_PREFIX_PATTERN = (
    r"^(?:dr\.?|prof\.?|mr\.?|mrs\.?|ms\.?|president|senator|governor|judge|chancellor|sir|chairman)\s+"
)


def parse_words_sequence(tokens: List[str]) -> Tuple[float, bool]:
    """
    Parses a sequence of English number tokens (e.g. ['twenty', 'five'] -> (25.0, False),
    ['twenty', 'first'] -> (21.0, True)).
    Returns (numerical_value, is_ordinal).
    """
    current = 0.0
    total = 0.0
    is_ordinal = False
    for tok in tokens:
        t = tok.lower().strip("- ")
        if not t:
            continue
        if t in WORD_ONES:
            current += WORD_ONES[t]
        elif t in WORD_TENS:
            current += WORD_TENS[t]
        elif t == "hundred":
            current = (current if current != 0 else 1.0) * 100.0
        elif t in WORD_SCALES:
            current = (current if current != 0 else 1.0) * float(WORD_SCALES[t])
            total += current
            current = 0.0
        elif t in ORDINAL_WORDS:
            current += ORDINAL_WORDS[t]
            is_ordinal = True
        elif t in ("and", "a", "an"):
            continue
    total += current
    return total, is_ordinal


def _is_pronoun_one(text: str, start: int, end: int) -> bool:
    """Detects if a single word 'one' is used as a pronoun rather than a factual quantity."""
    before = text[:start].rstrip().split()
    after = text[end:].lstrip().split()
    prev_w = re.sub(r"[^\w]", "", before[-1].lower()) if before else ""
    next_w = re.sub(r"[^\w]", "", after[0].lower()) if after else ""
    return prev_w in PRONOUN_ONE_PRECEDING or next_w in PRONOUN_ONE_FOLLOWING


def _matches_alias(alias: str, text: str) -> bool:
    """Matches an alias in text with accurate token boundaries and case sensitivity for ambiguous acronyms."""
    a_lower = alias.lower()
    prefix = r"\b" if alias[0].isalnum() else r"(?<!\w)"
    suffix = r"\b" if alias[-1].isalnum() else r"(?!\w)"
    pattern = prefix + re.escape(alias) + suffix

    if a_lower in AMBIGUOUS_SHORT_ACRONYMS and "." not in alias:
        # Require uppercase in text to distinguish acronym (e.g. WHO, US) from common pronoun/word
        return bool(re.search(prefix + re.escape(alias.upper()) + suffix, text))
    else:
        return bool(re.search(pattern, text, re.IGNORECASE))


def parse_numeric_items(text: str) -> List[NumericItem]:
    """
    Parses all typed numeric, percentage, currency, and ordinal values from text:
    - Currencies: symbols ($50, €100), codes (USD 50, CHF 45.50), words (50 dollars, twenty-five dollars), scales ($50M, 5 million dollars).
    - Percentages: 20%, 50 percent, 0.5%, twenty percent, twenty-five percent.
    - Ordinals: 1st, 2nd, 3rd, first, second, twenty-first.
    - Quantified scale: 5 million, 5,000,000, 5M, 2.5B, 10k.
    - Plain numbers & compound word numbers: 450, 1200, twenty-five, one hundred fifty (excluding pronoun 'one').
    """
    if not text:
        return []

    items: List[NumericItem] = []
    mask = [False] * len(text)

    def mark_mask(start: int, end: int) -> None:
        for i in range(start, end):
            mask[i] = True

    def is_masked(start: int, end: int) -> bool:
        return any(mask[i] for i in range(start, end))

    # Mask inline citation markers like [1], [24], [a], [1, 2], [1-3] so footnote indices are not extracted as factual quantities
    for cit_m in re.finditer(r"\[\s*(?:\d+|[a-zA-Z]+)(?:\s*[,;–-]\s*(?:\d+|[a-zA-Z]+))*\s*\]", text):
        mark_mask(cit_m.start(), cit_m.end())

    # 1. Currencies
    # 1a. Symbol + number + optional scale: $50, $50 million, $50M, $1,500,000, €100
    for m in re.finditer(
        r"([$€£¥₹])\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)\s*(k|m|b|t|thousand|million|billion|trillion)?\b",
        text,
        re.IGNORECASE,
    ):
        if is_masked(m.start(), m.end()):
            continue
        sym = m.group(1)
        unit = CURRENCY_SYMBOLS.get(sym, sym)
        num_v = float(m.group(2).replace(",", ""))
        sc = m.group(3)
        mult = SCALE_MULTIPLIERS.get(sc.lower(), 1) if sc else 1
        val = num_v * mult
        raw = _format_numeric_str(val, NumericCategory.CURRENCY, unit)
        items.append(NumericItem(val=val, category=NumericCategory.CURRENCY, unit=unit, raw=raw))
        mark_mask(m.start(), m.end())

    # 1b. Currency code + number + optional scale: USD 50, EUR 20 million, CHF 45.50
    for m in re.finditer(
        r"\b(USD|EUR|GBP|JPY|INR|CHF|CAD|AUD|CNY)\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)\s*(k|m|b|t|thousand|million|billion|trillion)?\b",
        text,
        re.IGNORECASE,
    ):
        if is_masked(m.start(), m.end()):
            continue
        unit = m.group(1).upper()
        num_v = float(m.group(2).replace(",", ""))
        sc = m.group(3)
        mult = SCALE_MULTIPLIERS.get(sc.lower(), 1) if sc else 1
        val = num_v * mult
        raw = _format_numeric_str(val, NumericCategory.CURRENCY, unit)
        items.append(NumericItem(val=val, category=NumericCategory.CURRENCY, unit=unit, raw=raw))
        mark_mask(m.start(), m.end())

    # 1c. Number + optional scale + currency word/code: 50 dollars, 5 million dollars, 1500000 dollars, 50 USD, 45.5 Swiss Francs
    for m in re.finditer(
        r"\b(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)\s*(k|m|b|t|thousand|million|billion|trillion)?\s*(dollars?|usd|euros?|eur|pounds?|gbp|yen|jpy|rupees?|inr|francs?|chf|swiss\s+francs?|cad|aud|yuan|cny)\b",
        text,
        re.IGNORECASE,
    ):
        if is_masked(m.start(), m.end()):
            continue
        curr_w = re.sub(r"\s+", " ", m.group(3).lower())
        unit = CURRENCY_WORDS.get(curr_w, curr_w.upper())
        num_v = float(m.group(1).replace(",", ""))
        sc = m.group(2)
        mult = SCALE_MULTIPLIERS.get(sc.lower(), 1) if sc else 1
        val = num_v * mult
        raw = _format_numeric_str(val, NumericCategory.CURRENCY, unit)
        items.append(NumericItem(val=val, category=NumericCategory.CURRENCY, unit=unit, raw=raw))
        mark_mask(m.start(), m.end())

    # 1d. Compound word number + currency word: twenty-five dollars, five million dollars, one hundred fifty euros
    for m in WORD_CURRENCY_RE.finditer(text):
        if is_masked(m.start(), m.end()):
            continue
        word_phrase = m.group(1)
        curr_w = re.sub(r"\s+", " ", m.group(2).lower())
        unit = CURRENCY_WORDS.get(curr_w, curr_w.upper())
        tokens = re.split(r"[- ]+", word_phrase)
        val, _ = parse_words_sequence(tokens)
        if val > 0:
            raw = _format_numeric_str(val, NumericCategory.CURRENCY, unit)
            items.append(NumericItem(val=val, category=NumericCategory.CURRENCY, unit=unit, raw=raw))
            mark_mask(m.start(), m.end())

    # 2. Percentages
    # 2a. Digits + percent: 20%, 20 percent, 0.5%, .5%
    for m in re.finditer(
        r"((?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+))\s*(?:%|percent|percentage|per\s+cent)\b|((?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+))%",
        text,
        re.IGNORECASE,
    ):
        if is_masked(m.start(), m.end()):
            continue
        num_str = m.group(1) or m.group(2)
        val = float(num_str.replace(",", ""))
        raw = _format_numeric_str(val, NumericCategory.PERCENTAGE)
        items.append(NumericItem(val=val, category=NumericCategory.PERCENTAGE, unit="%", raw=raw))
        mark_mask(m.start(), m.end())

    # 2b. Compound word number + percent: twenty percent, twenty-five percent, five percent
    for m in WORD_PCT_RE.finditer(text):
        if is_masked(m.start(), m.end()):
            continue
        word_phrase = m.group(1)
        tokens = re.split(r"[- ]+", word_phrase)
        val, _ = parse_words_sequence(tokens)
        if val > 0:
            raw = _format_numeric_str(val, NumericCategory.PERCENTAGE)
            items.append(NumericItem(val=val, category=NumericCategory.PERCENTAGE, unit="%", raw=raw))
            mark_mask(m.start(), m.end())

    # 3. Ordinals
    # 3a. Digits + suffix: 1st, 2nd, 3rd, 4th, 21st
    for m in re.finditer(r"\b(\d+)(?:st|nd|rd|th)\b", text, re.IGNORECASE):
        if is_masked(m.start(), m.end()):
            continue
        val = float(m.group(1))
        raw = _format_numeric_str(val, NumericCategory.ORDINAL)
        items.append(NumericItem(val=val, category=NumericCategory.ORDINAL, unit="ordinal", raw=raw))
        mark_mask(m.start(), m.end())

    # 3b. Ordinal words / compound ordinals: first, second, twenty-first
    for m in WORD_ORD_RE.finditer(text):
        if is_masked(m.start(), m.end()):
            continue
        word_phrase = m.group(1)
        tokens = re.split(r"[- ]+", word_phrase)
        val, is_ord = parse_words_sequence(tokens)
        if is_ord and val > 0:
            raw = _format_numeric_str(val, NumericCategory.ORDINAL)
            items.append(NumericItem(val=val, category=NumericCategory.ORDINAL, unit="ordinal", raw=raw))
            mark_mask(m.start(), m.end())

    # 4. Cardinal scale multipliers
    # 4a. Digits + scale: 5 million, 5,000,000, 5M, 2.5B, 10k
    for m in re.finditer(
        r"\b(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)\s*(thousand|million|billion|trillion|[KkMBTt])\b",
        text,
    ):
        if is_masked(m.start(), m.end()):
            continue
        sc = m.group(2)
        mult = SCALE_MULTIPLIERS.get(sc.lower(), 1)
        val = float(m.group(1).replace(",", "")) * mult
        raw = _format_numeric_str(val, NumericCategory.CARDINAL)
        items.append(NumericItem(val=val, category=NumericCategory.CARDINAL, raw=raw))
        mark_mask(m.start(), m.end())

    # 5. Standalone numbers with commas or plain digits
    for m in re.finditer(
        r"(?<![A-Za-z0-9])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?![A-Za-z0-9]|\.\d)",
        text,
    ):
        if is_masked(m.start(), m.end()):
            continue
        val = float(m.group(1).replace(",", ""))
        raw = _format_numeric_str(val, NumericCategory.CARDINAL)
        items.append(NumericItem(val=val, category=NumericCategory.CARDINAL, raw=raw))
        mark_mask(m.start(), m.end())

    # 6. Compound word cardinal numbers (e.g. twenty-five, one hundred fifty, two, excluding pronoun one)
    for m in WORD_CARD_RE.finditer(text):
        if is_masked(m.start(), m.end()):
            continue
        word_phrase = m.group(1).strip()
        tokens = re.split(r"[- ]+", word_phrase)
        if len(tokens) == 1 and tokens[0].lower() == "one":
            if _is_pronoun_one(text, m.start(), m.end()):
                continue
        val, is_ord = parse_words_sequence(tokens)
        if val > 0 and not is_ord:
            raw = _format_numeric_str(val, NumericCategory.CARDINAL)
            items.append(NumericItem(val=val, category=NumericCategory.CARDINAL, raw=raw))
            mark_mask(m.start(), m.end())

    return items


def extract_numbers_and_percentages(text: str) -> Set[str]:
    """
    Extracts normalized numbers, percentages, currencies, and ordinals from text
    as human-readable string tokens.
    """
    return {item.raw for item in parse_numeric_items(text)}


def match_numeric_items(
    orig_items: List[NumericItem], cand_items: List[NumericItem]
) -> Tuple[List[str], List[str], List[str]]:
    """
    Performs 1-to-1 typed matching between original and candidate numeric items.
    Returns: (missing_numbers, extra_percentages, extra_numbers)
    """
    matched_cand_indices: Set[int] = set()
    missing: List[str] = []

    for o in orig_items:
        match_idx = None
        for c_idx, c in enumerate(cand_items):
            if c_idx not in matched_cand_indices and are_numeric_items_compatible(o, c):
                match_idx = c_idx
                break
        if match_idx is not None:
            matched_cand_indices.add(match_idx)
        else:
            missing.append(o.raw)

    extra_pcts: List[str] = []
    extra_nums: List[str] = []
    for c_idx, c in enumerate(cand_items):
        if c_idx not in matched_cand_indices:
            if c.category == NumericCategory.PERCENTAGE or c.is_pct:
                extra_pcts.append(c.raw)
            else:
                extra_nums.append(c.raw)

    return missing, extra_pcts, extra_nums


def has_negation(text: str) -> bool:
    """
    Detects whether text contains explicit clausal or predicate negation.
    Masks non-negation idioms like 'not only ... but also', 'No. <digit>', 'No <digit>',
    'no doubt', 'without hesitation', and 'without delay'.
    """
    if not text:
        return False

    # 1. Mask non-negation idioms
    # Mask correlative conjunctions: "not only", "not just", "not merely"
    cleaned = re.sub(r"\bnot\s+(?:only|just|merely)\b", "also", text, flags=re.IGNORECASE)
    # Mask number abbreviation: "No. <digit>" or "No <digit>" -> "num "
    cleaned = re.sub(r"\bno\.?\s*(?=\d)", "num ", cleaned, flags=re.IGNORECASE)
    # Mask idiomatic certainty phrases: "no doubt", "no wonder"
    cleaned = re.sub(r"\bno\s+(?:doubt|wonder)\b", "certainly", cleaned, flags=re.IGNORECASE)
    # Mask non-negating prepositional phrases: "without hesitation", "without delay", "without doubt", "without question"
    cleaned = re.sub(
        r"\bwithout\s+(?:hesitation|delay|doubt|question)\b", "promptly", cleaned, flags=re.IGNORECASE
    )

    # 2. Check regex clausal negation patterns
    for pattern in CLAUSAL_NEGATION_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            return True

    # 3. Check dependency parse with spaCy if available
    if nlp is not None:
        try:
            doc = nlp(cleaned)
            for token in doc:
                if token.dep_ == "neg":
                    return True
        except Exception:
            pass

    return False


def check_sentiment_polarity(
    original_text: str, candidate_text: str
) -> Tuple[bool, Optional[str], float, float]:
    """
    Dual-layer polarity check Layer B: Offline VADER sentiment intensity analysis.
    Verifies that candidate text does not flip semantic stance/polarity:
    - Original strong negative (<= -0.4) becoming positive (>= +0.2).
    - Original strong positive (>= +0.4) becoming negative (<= -0.2).
    """
    if vader_analyzer is None or not original_text or not candidate_text:
        return True, None, 0.0, 0.0

    try:
        orig_scores = vader_analyzer.polarity_scores(original_text)
        cand_scores = vader_analyzer.polarity_scores(candidate_text)
        orig_compound = float(orig_scores.get("compound", 0.0))
        cand_compound = float(cand_scores.get("compound", 0.0))
    except Exception:
        return True, None, 0.0, 0.0

    if orig_compound <= -0.4 and cand_compound >= 0.2:
        return (
            False,
            f"Sentiment polarity flipped: original was negative ({orig_compound:.2f}) but candidate is positive ({cand_compound:.2f}).",
            orig_compound,
            cand_compound,
        )

    if orig_compound >= 0.4 and cand_compound <= -0.2:
        return (
            False,
            f"Sentiment polarity flipped: original was positive ({orig_compound:.2f}) but candidate is negative ({cand_compound:.2f}).",
            orig_compound,
            cand_compound,
        )

    return True, None, orig_compound, cand_compound


def extract_named_entities(text: str) -> List[str]:
    """
    Extracts significant named entities (people, organizations, locations, dates, money, etc.)
    using spaCy NER with capitalization fallback.
    """
    if not text:
        return []

    entities = []
    if nlp is not None:
        try:
            doc = nlp(text)
            for ent in doc.ents:
                if ent.label_ in NAMED_ENTITY_LABELS:
                    start_tok = ent.start
                    end_tok = ent.end
                    # If currency symbol immediately precedes entity span, include it
                    if start_tok > 0 and doc[start_tok - 1].text in CURRENCY_SYMBOLS:
                        clean_ent = doc[start_tok - 1 : end_tok].text.strip()
                    else:
                        clean_ent = ent.text.strip()
                    if (
                        len(clean_ent) > 1
                        and re.search(r"[A-Za-z0-9]", clean_ent)
                        and clean_ent not in entities
                    ):
                        entities.append(clean_ent)
            return entities
        except Exception:
            pass

    # Fallback when spaCy is unavailable
    matches = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
    for m in matches:
        if m not in entities and len(m) > 1:
            entities.append(m)
    return entities


def is_entity_preserved(entity: str, candidate_text: str) -> bool:
    """
    Determines if a named entity is preserved in candidate text.
    Handles exact matches, numeric/currency compatibility, core dates vs modifiers,
    corporate suffix stripping, personal honorific stripping, acronym/alias mapping,
    and surname coreference preservation.
    """
    candidate_lower = candidate_text.lower()
    entity_lower = entity.lower().strip()
    if not entity_lower:
        return True

    # 1. Exact substring match (case-insensitive)
    if entity_lower in candidate_lower:
        return True

    # 2. Numeric / Currency check
    ent_num_items = parse_numeric_items(entity)
    if ent_num_items:
        cand_num_items = parse_numeric_items(candidate_text)
        if all(
            any(
                are_numeric_items_compatible(ei, ci)
                or (abs(ei.val - ci.val) < 1e-6 and ei.category in (NumericCategory.CARDINAL, NumericCategory.CURRENCY) and ci.category in (NumericCategory.CARDINAL, NumericCategory.CURRENCY))
                for ci in cand_num_items
            )
            for ei in ent_num_items
        ):
            return True

    # 2b. Currency Code / Word check (when spaCy tags ISO currency codes like CHF or USD as ORG)
    curr_code = entity.upper()
    if curr_code in {"USD", "EUR", "GBP", "JPY", "INR", "CHF", "CAD", "AUD", "CNY"} or entity_lower in CURRENCY_WORDS:
        unit = CURRENCY_WORDS.get(entity_lower, curr_code)
        cand_num_items = parse_numeric_items(candidate_text)
        if any(ci.category == NumericCategory.CURRENCY and ci.unit == unit for ci in cand_num_items):
            return True

    # 3. Core Dates (4-digit years like 1995, 1776, 2024)
    years = re.findall(r"\b(?:1[7-9]|20)\d{2}\b", entity)
    if years:
        if all(re.search(r"\b" + y + r"\b", candidate_lower) for y in years):
            return True

    # 4. Descriptive temporal modifiers without digits (allowed to be condensed for brevity)
    words_in_ent = [w.lower() for w in re.findall(r"\b[A-Za-z]+\b", entity)]
    if words_in_ent and not re.search(r"\d", entity):
        if all(w in (ENTITY_STOP_WORDS | TEMPORAL_DESCRIPTIVE_WORDS) for w in words_in_ent):
            return True

    # 5. Corporate suffix stripping
    stripped_corp = re.sub(CORPORATE_SUFFIX_PATTERN, "", entity_lower, flags=re.IGNORECASE).strip(" ,.")
    if stripped_corp and re.search(r"\b" + re.escape(stripped_corp) + r"\b", candidate_lower):
        return True

    # 6. Honorific / title prefix stripping
    base_for_title = stripped_corp if stripped_corp else entity_lower
    stripped_title = re.sub(HONORIFIC_PREFIX_PATTERN, "", base_for_title, flags=re.IGNORECASE).strip(" ,.")
    if stripped_title and re.search(r"\b" + re.escape(stripped_title) + r"\b", candidate_lower):
        return True

    # 7. Alias / acronym mapping with bidirectional cluster expansion
    names_to_check = [entity_lower]
    if stripped_corp and stripped_corp != entity_lower:
        names_to_check.append(stripped_corp)
    if stripped_title and stripped_title not in names_to_check:
        names_to_check.append(stripped_title)

    for n in names_to_check:
        clean_name = re.sub(r"^(?:the|an?)\s+", "", n).strip()
        if clean_name in ENTITY_ALIASES:
            for alias in ENTITY_ALIASES[clean_name]:
                if _matches_alias(alias, candidate_text):
                    return True

    # 8. Person surname / coreference preservation (e.g. Dr. Albert Einstein -> Einstein, Dr. Sam Lee -> Lee)
    # Applied to multi-word person names after title stripping, without matching generic location/org words.
    tokens = [t.strip(",. \"'()") for t in (stripped_title if stripped_title else entity).split()]
    if len(tokens) >= 2:
        surname = tokens[-1]
        s_lower = surname.lower()
        if (
            len(surname) >= 2
            and s_lower not in ENTITY_STOP_WORDS
            and s_lower not in TEMPORAL_DESCRIPTIVE_WORDS
        ):
            if re.search(r"\b" + re.escape(surname) + r"\b", candidate_text, re.IGNORECASE):
                return True

    return False


def check_meaning_preservation(original_text: str, candidate_text: str) -> Dict[str, Any]:
    """
    Validates whether the candidate simplified text preserves essential factual meaning:
    1. Preserves typed numbers, percentages, currencies, and scale multipliers without alteration or hallucination.
    2. Maintains dual-layer polarity: syntactic negation and VADER sentiment stance.
    3. Preserves key named entities (people, organizations, locations, core dates).

    Returns a detailed validation report dictionary.
    """
    issues = []

    # Handle empty / blank cases
    if not original_text or not original_text.strip():
        return {
            "passed": True,
            "numbers_preserved": True,
            "negation_preserved": True,
            "sentiment_preserved": True,
            "polarity_preserved": True,
            "entities_preserved": True,
            "issues": [],
            "original_numbers": [],
            "missing_numbers": [],
            "extra_percentages": [],
            "extra_numbers": [],
            "original_entities": [],
            "missing_entities": [],
            "original_has_negation": False,
            "candidate_has_negation": False,
            "original_sentiment": 0.0,
            "candidate_sentiment": 0.0,
        }

    if not candidate_text or not candidate_text.strip():
        orig_items = parse_numeric_items(original_text)
        orig_nums = sorted(list({item.raw for item in orig_items}))
        orig_ents = extract_named_entities(original_text)
        orig_compound = 0.0
        if vader_analyzer is not None:
            try:
                orig_scores = vader_analyzer.polarity_scores(original_text)
                orig_compound = float(orig_scores.get("compound", 0.0))
            except Exception:
                orig_compound = 0.0
        return {
            "passed": False,
            "numbers_preserved": False,
            "negation_preserved": False,
            "sentiment_preserved": False,
            "polarity_preserved": False,
            "entities_preserved": False,
            "issues": ["Candidate text is empty or blank."],
            "original_numbers": orig_nums,
            "missing_numbers": orig_nums,
            "extra_percentages": [],
            "extra_numbers": [],
            "original_entities": orig_ents,
            "missing_entities": orig_ents,
            "original_has_negation": has_negation(original_text),
            "candidate_has_negation": False,
            "original_sentiment": orig_compound,
            "candidate_sentiment": 0.0,
        }

    # 1. Typed Numbers, Currencies, and Percentages Check
    orig_items = parse_numeric_items(original_text)
    cand_items = parse_numeric_items(candidate_text)

    missing_numbers, extra_pcts, extra_nums = match_numeric_items(orig_items, cand_items)
    numbers_preserved = (
        len(missing_numbers) == 0 and len(extra_pcts) == 0 and len(extra_nums) == 0
    )
    if missing_numbers:
        issues.append(f"Missing numbers/percentages: {missing_numbers}")
    if extra_pcts:
        issues.append(f"Altered or introduced percentages: {extra_pcts}")
    if extra_nums:
        issues.append(f"Altered or introduced numbers: {extra_nums}")

    # 2. Dual-Layer Polarity Check (Syntactic Negation + Semantic Sentiment)
    orig_neg = has_negation(original_text)
    cand_neg = has_negation(candidate_text)
    negation_preserved = (orig_neg == cand_neg)

    if not negation_preserved:
        if orig_neg and not cand_neg:
            issues.append(
                "Negation polarity flipped: original has negation but candidate is affirmative."
            )
        else:
            issues.append(
                "Negation polarity flipped: original is affirmative but candidate introduced negation."
            )

    sentiment_preserved, sentiment_issue, orig_compound, cand_compound = check_sentiment_polarity(
        original_text, candidate_text
    )
    if not sentiment_preserved and sentiment_issue:
        issues.append(sentiment_issue)

    polarity_preserved = negation_preserved and sentiment_preserved

    # 3. Named Entities Check
    orig_entities = extract_named_entities(original_text)
    missing_entities = []
    for ent in orig_entities:
        if not is_entity_preserved(ent, candidate_text):
            missing_entities.append(ent)

    entities_preserved = len(missing_entities) == 0
    if not entities_preserved:
        issues.append(f"Missing named entities: {missing_entities}")

    passed = numbers_preserved and polarity_preserved and entities_preserved

    return {
        "passed": passed,
        "numbers_preserved": numbers_preserved,
        "negation_preserved": negation_preserved,
        "sentiment_preserved": sentiment_preserved,
        "polarity_preserved": polarity_preserved,
        "entities_preserved": entities_preserved,
        "issues": issues,
        "original_numbers": sorted(list({item.raw for item in orig_items})),
        "missing_numbers": missing_numbers,
        "extra_percentages": extra_pcts,
        "extra_numbers": extra_nums,
        "original_entities": orig_entities,
        "missing_entities": missing_entities,
        "original_has_negation": orig_neg,
        "candidate_has_negation": cand_neg,
        "original_sentiment": orig_compound,
        "candidate_sentiment": cand_compound,
    }


def is_meaning_preserved(original_text: str, candidate_text: str) -> bool:
    """
    Convenience function returning True if candidate text preserves meaning,
    False otherwise.
    """
    report = check_meaning_preservation(original_text, candidate_text)
    return report["passed"]
