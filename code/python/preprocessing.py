import re
import spacy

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
    # Remove citation brackets like [1], [a], [24], [1, 2], [1-3], [12, 15]
    text = re.sub(r"\[\s*(?:\d+|[a-zA-Z]+)(?:\s*[,;–-]\s*(?:\d+|[a-zA-Z]+))*\s*\]", "", text)
    # Ensure space after closing parenthesis followed by punctuation and a letter
    text = re.sub(r"(\))\s*([.?!])\s*([A-Za-z])", r"\1\2 \3", text)
    # Ensure space between period/question/exclamation and capitalized word
    text = re.sub(r"([.?!])([A-Z])", r"\1 \2", text)
    # Collapse multiple whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def segment_sentences(text: str):
    cleaned = clean_text(text)
    doc = nlp(cleaned)
    return [sent.text.strip() for sent in doc.sents]


def process_sentence(sent_span, sent_id: int):
    return {
        "id": sent_id,
        "raw_text": sent_span.text.strip(),
        "tokens": [token.text for token in sent_span],
        "pos_tags": [token.pos_ for token in sent_span],
    }


def preprocess(text: str):
    cleaned = clean_text(text)
    doc = nlp(cleaned)

    return [
        process_sentence(sent, i)
        for i, sent in enumerate(doc.sents)
    ]