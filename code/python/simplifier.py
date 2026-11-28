import re
import spacy

try:
    from .lexicon import WORD_REPLACEMENTS, CONTEXT_REPLACEMENTS, PROTECTED_PHRASES
except ImportError:
    from lexicon import WORD_REPLACEMENTS, CONTEXT_REPLACEMENTS, PROTECTED_PHRASES

nlp = spacy.load("en_core_web_sm")


def clean_text(text: str) -> str:
    """
    Cleans raw text before analysis:
    1. Removes inline citations (e.g., [1], [a], [23]).
    2. Inserts missing spaces between sentence-ending punctuation and the next word.
    3. Normalizes whitespace.
    """
    if not text:
        return ""
    text = re.sub(r"\[\s*(?:\d+|[a-zA-Z]+)\s*\]", "", text)
    text = re.sub(r"(\))\s*([.?!])\s*([A-Za-z])", r"\1\2 \3", text)
    text = re.sub(r"([.?!])([A-Z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_punctuation_boundaries(text: str) -> str:
    """
    Split independent clauses joined by semicolons or strong dashes
    into separate, well-capitalized sentences.
    """
    # Semicolons: "first clause; second clause" -> "first clause. Second clause"
    def replace_semicolon(match):
        following_char = match.group(1)
        return ". " + following_char.upper()

    text = re.sub(r";\s+([A-Za-z])", replace_semicolon, text)

    # Em-dashes / double hyphens with spaces: " - " or " — "
    def replace_dash(match):
        following_char = match.group(1)
        return ". " + following_char.upper()

    text = re.sub(r"\s+(?:—|--)\s+([A-Za-z])", replace_dash, text)

    return text


def _split_subordinate_clause(sentence, sentence_text: str):
    """
    Splits sentences beginning with 'Although', 'Even though', or 'While'
    into two sentences connected with 'However, '.
    """
    lower = sentence_text.lower()
    matched_prefix = None
    for prefix in ["although ", "even though ", "while "]:
        if lower.startswith(prefix):
            matched_prefix = prefix
            break

    if not matched_prefix:
        return None

    # Find the subordinate conjunction token
    first_word = matched_prefix.split()[0]
    marker = next(
        (token for token in sentence if token.lower_ == first_word),
        None,
    )

    if marker is None or marker.dep_ not in {"mark", "advmod"}:
        # Fallback to comma search if dependency tree is loose
        first_comma = sentence_text.find(",")
        if first_comma != -1 and first_comma < len(sentence_text) - 5:
            first_part = sentence_text[len(matched_prefix):first_comma].strip()
            second_part = sentence_text[first_comma + 1:].strip()
            if first_part and second_part:
                first_part = first_part[0].upper() + first_part[1:]
                if not first_part.endswith("."):
                    first_part += "."
                return [first_part, f"However, {second_part}"]
        return None

    clause_root = marker.head
    clause_words = [
        token for token in clause_root.subtree
        if not token.is_punct and not token.is_space
    ]

    if not clause_words:
        return None

    clause_end = max(token.i for token in clause_words)
    main_root = sentence.root

    separator = next(
        (
            token for token in sentence
            if token.text == "," and clause_end < token.i <= main_root.i
        ),
        None,
    )

    if separator is None:
        separator = next(
            (token for token in sentence if token.text == ","),
            None,
        )

    if separator is not None:
        split_position = separator.idx - sentence.start_char
        first_part = sentence_text[:split_position].strip()
        second_part = sentence_text[split_position + 1:].strip()

        # Remove the leading subordinating conjunction
        pattern = r"^(?:" + re.escape(matched_prefix.strip()) + r")\s+"
        first_part = re.sub(pattern, "", first_part, flags=re.IGNORECASE).strip()

        if first_part and second_part:
            first_part = first_part[0].upper() + first_part[1:]
            if not first_part.endswith("."):
                first_part += "."

            return [first_part, f"However, {second_part}"]

    return None


def _split_relative_clause(sentence, sentence_text: str):
    """
    Splits non-restrictive relative clauses:
    "..., which [verb]..." -> "... . This [verb]..."
    """
    words = sentence_text.split()
    if len(words) < 10:
        return None

    # Look for ', which '
    rel_match = re.search(r",\s+which\s+([A-Za-z]+)", sentence_text, re.IGNORECASE)
    if not rel_match:
        return None

    split_start = rel_match.start()
    following_word = rel_match.group(1)

    first_part = sentence_text[:split_start].strip()
    second_part = sentence_text[rel_match.end() - len(following_word):].strip()

    if len(first_part.split()) >= 4 and len(second_part.split()) >= 3:
        if not first_part.endswith("."):
            first_part += "."
        second_part = f"This {second_part}"
        return [first_part, second_part]

    return None


def _split_causal_clause(sentence, sentence_text: str):
    """
    Splits long sentences (>= 16 words) conjoined by 'due to the fact that',
    'owing to the fact that', ', because ', or ', since ':
    '... because ...' -> '... . This is because ...'
    """
    words = sentence_text.split()
    if len(words) < 16:
        return None

    match = re.search(
        r",?\s+(due to the fact that|owing to the fact that|because|since)\s+([A-Za-z]+)",
        sentence_text,
        re.IGNORECASE,
    )
    if not match:
        return None

    first_part = sentence_text[:match.start()].strip()
    remainder = sentence_text[match.end():].strip()
    next_word = match.group(2)

    if len(first_part.split()) < 5 or len(remainder.split()) < 4:
        return None

    if not first_part.endswith("."):
        first_part += "."

    second_part = f"This is because {next_word} {remainder}"
    return [first_part, second_part]


def _split_compound_conjunction(sentence, sentence_text: str):
    """
    Splits long compound sentences (> 18 words) conjoined by
    ', and ', ', but ', ', yet ', ', so ' when both sides are independent clauses.
    Ensures that lists of nouns (Oxford commas) are never split into fragments.
    """
    words = sentence_text.split()
    if len(words) < 18:
        return None

    for token in sentence:
        if token.lower_ in {"and", "but", "yet", "so"} and token.dep_ == "cc":
            # Conjunction head must be a VERB or AUX, NOT a noun or adjective
            head = token.head
            if head.pos_ not in {"VERB", "AUX"}:
                continue

            # Look for the conjoined verb
            conj_verb = next(
                (child for child in head.children if child.dep_ == "conj" and child.pos_ in {"VERB", "AUX"}),
                None,
            )
            if conj_verb is None and head.dep_ == "conj":
                conj_verb = head

            if conj_verb is None:
                continue

            # Verify the conjoined clause has its own explicit subject
            has_subject = any(
                c.dep_ in {"nsubj", "nsubjpass", "csubj"}
                for c in conj_verb.children
            )
            if not has_subject:
                continue

            # Check that a comma precedes the conjunction
            prev_token = sentence[token.i - 1] if token.i > 0 else None
            if prev_token is None or prev_token.text != ",":
                continue

            split_pos = prev_token.idx - sentence.start_char
            first_part = sentence_text[:split_pos].strip()

            conjunction = token.lower_
            remainder_start = token.idx - sentence.start_char + len(token.text)
            remainder = sentence_text[remainder_start:].strip()

            if len(first_part.split()) < 7 or len(remainder.split()) < 5:
                continue

            if not first_part.endswith("."):
                first_part += "."

            if conjunction == "and":
                second_part = f"Also, {remainder}"
            elif conjunction in {"but", "yet"}:
                second_part = f"However, {remainder}"
            elif conjunction == "so":
                second_part = f"Therefore, {remainder}"
            else:
                second_part = f"{conjunction.capitalize()} {remainder}"

            return [first_part, second_part]

    return None


def simplify_sentences(text: str) -> str:
    """
    Parses text and applies syntactic sentence splitting across:
    1. Subordinate contrast clauses ('Although', 'Even though', 'While')
    2. Non-restrictive relative clauses (', which ...')
    3. Long compound sentences with coordinating conjunctions (', and', ', but')
    """
    doc = nlp(text)
    simplified_sentences = []

    for sentence in doc.sents:
        sentence_text = sentence.text.strip()
        if not sentence_text:
            continue

        # 1. Try subordinate clause splitting
        sub_split = _split_subordinate_clause(sentence, sentence_text)
        if sub_split:
            simplified_sentences.extend(sub_split)
            continue

        # 2. Try relative clause splitting
        rel_split = _split_relative_clause(sentence, sentence_text)
        if rel_split:
            simplified_sentences.extend(rel_split)
            continue

        # 3. Try compound conjunction splitting
        comp_split = _split_compound_conjunction(sentence, sentence_text)
        if comp_split:
            simplified_sentences.extend(comp_split)
            continue

        # 4. Try causal clause splitting
        causal_split = _split_causal_clause(sentence, sentence_text)
        if causal_split:
            simplified_sentences.extend(causal_split)
            continue

        simplified_sentences.append(sentence_text)

    return " ".join(simplified_sentences)


def simplify_context(text: str) -> str:
    """
    Replaces multi-word bureaucratic and verbose phrases with concise equivalents.
    Processes longest phrases first to prevent partial substring collision.
    """
    replacements = sorted(
        CONTEXT_REPLACEMENTS.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )

    for phrase, replacement in replacements:
        pattern = re.compile(re.escape(phrase), re.IGNORECASE)

        def replace_phrase(match):
            original = match.group(0)
            if original.isupper():
                return replacement.upper()
            if original[0].isupper():
                return replacement.capitalize()
            return replacement

        text = pattern.sub(replace_phrase, text)

    return text


def simplify_words(text: str) -> str:
    """
    Performs case-preserving lexical substitution for polysyllabic and complex words,
    while safeguarding protected domain phrases.
    """
    protected_phrases = {}

    combined_protected = "|".join(f"(?:{p})" for p in PROTECTED_PHRASES)
    pattern = re.compile(combined_protected, re.IGNORECASE)

    def protect_phrase(match):
        placeholder = f"ZXQPROTECTED{len(protected_phrases)}QXZ"
        protected_phrases[placeholder] = match.group(0)
        return placeholder

    text = pattern.sub(protect_phrase, text)

    def replace_word(match):
        word = match.group(0)
        replacement = WORD_REPLACEMENTS.get(word.lower())

        if replacement is None:
            return word

        if word.isupper():
            return replacement.upper()

        if word.istitle():
            return replacement.capitalize()

        return replacement

    text = re.sub(r"\b[A-Za-z]+\b", replace_word, text)

    for placeholder, phrase in protected_phrases.items():
        text = text.replace(placeholder, phrase)

    return text


def simplify_text(text: str) -> str:
    """
    Master simplification pipeline:
    1. Cleans input (removes citation brackets, fixes glued punctuation)
    2. Splits punctuation boundaries (semicolons, dashes)
    3. Syntactically splits complex and compound sentences
    4. Replaces verbose multi-word context expressions
    5. Performs lexical simplification with case and domain protection
    """
    if not text or not text.strip():
        return text

    text = clean_text(text)
    text = split_punctuation_boundaries(text)
    text = simplify_sentences(text)
    text = simplify_context(text)
    text = simplify_words(text)

    # Normalize double spaces that may result from clause transformations
    text = re.sub(r"[ \t]+", " ", text).strip()

    return text


if __name__ == "__main__":
    sample = """
    Although the administration utilized substantial computational resources in order to facilitate the evaluation, 
    the methodology demonstrated significant improvements; subsequently, the team conducted an investigation, 
    which will assist future initiatives.
    """
    print("Original:\n", sample.strip())
    print("\nSimplified:\n", simplify_text(sample))
