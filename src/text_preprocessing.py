"""Unicode-safe Marathi-ONLY (Devanagari) text preprocessing utilities.

Key design details for Marathi Fake News Detection:
- Applies Unicode NFC normalization so decomposed Devanagari sequences unify cleanly.
- Keeps ONLY Marathi / Devanagari script characters (U+0900..U+0963, U+0970..U+097F),
  removing ALL English/Latin text, URLs, @mentions, digits (ASCII 0-9 & Devanagari ०-९),
  dandas (। ॥), punctuation, and OCR box-drawing artifacts.
- Filters out stray tokens that do not contain at least one real Devanagari letter
  (consonant or independent vowel), preserving valid Marathi words with matras/virama.
- Provides a Devanagari-safe whitespace tokenizer (unlike regex \\b\\w+\\b, which splits
  Marathi words wrongly at combining vowel signs / matras such as ा, ि, ी, ु, ू, े, ं, ्).
- Includes Marathi watermark / fact-check verdict detection for dataset leakage auditing
  and Experiment B (watermark-scrubbed ablation).
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Tuple

from src.config import MARATHI_STOPWORDS, MARATHI_WATERMARK_PATTERNS

# Compiled regex patterns
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
HANDLE_RE = re.compile(r"@\w+")
# Remove XML/Excel illegal control chars & invisible zero-width chars
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\ufeff]")
# Keep ONLY Devanagari letters/marks (EXCLUDE danda U+0964-0965 & Devanagari digits U+0966-096F) and whitespace
NON_DEVANAGARI_RE = re.compile(r"[^\u0900-\u0963\u0970-\u097F\s]")
MULTI_SPACE_RE = re.compile(r"\s+")
# Real Devanagari letter (vowel or consonant, not a standalone matra/symbol)
DEVANAGARI_LETTER_RE = re.compile(r"[\u0904-\u0939\u0958-\u0961\u0972-\u097F]")
DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
ALPHA_OR_DEVA_RE = re.compile(r"[\u0900-\u097Fa-zA-Z]")
ASCII_LETTER_RE = re.compile(r"[a-zA-Z]")

COMPILED_MARATHI_WATERMARKS: List[Tuple[str, re.Pattern[str]]] = [
    (pat, re.compile(pat, flags=re.IGNORECASE)) for pat in MARATHI_WATERMARK_PATTERNS
]


def sanitize_for_excel(text: object) -> object:
    """Strip illegal XML/Excel control characters so openpyxl export never fails."""
    if not isinstance(text, str):
        return text
    return CTRL_RE.sub(" ", text)


def normalize_unicode(text: str) -> str:
    """Normalize text to NFC and remove invisible/control characters."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = CTRL_RE.sub(" ", text)
    return text


def detect_watermark_hits(marathi_text: str) -> List[str]:
    """Return unique Marathi watermark/fact-check verdict terms found in text."""
    if not marathi_text:
        return []
    text = normalize_unicode(marathi_text)
    hits: List[str] = []
    seen = set()
    for _, regex in COMPILED_MARATHI_WATERMARKS:
        for m in regex.finditer(text):
            token = m.group(0).strip()
            if token and token not in seen:
                seen.add(token)
                hits.append(token)
    return hits


def strip_watermark_terms(text: str) -> str:
    """Remove known Marathi fact-check verdict/stamp terms and portal watermarks (Exp B)."""
    out = text
    for _, regex in COMPILED_MARATHI_WATERMARKS:
        out = regex.sub(" ", out)
    return out


def is_meaningful_marathi_token(token: str, remove_stopwords: bool = False) -> bool:
    """Keep tokens containing at least one real Devanagari letter (no Latin/digits)."""
    if not token:
        return False
    if ASCII_LETTER_RE.search(token):
        return False
    if not DEVANAGARI_LETTER_RE.search(token):
        return False
    if remove_stopwords and token in MARATHI_STOPWORDS:
        return False
    return True


def clean_text(
    raw_text: str,
    strip_watermarks: bool = False,
    remove_stopwords: bool = False,
) -> str:
    """Extract and clean strictly Marathi/Devanagari-ONLY text from OCR output.

    All English/Latin words, URLs, @mentions, numbers (0-9 and ०-९), and punctuation
    are removed so ML models train strictly on Marathi/Devanagari script text.
    """
    if not raw_text or not isinstance(raw_text, str):
        return ""

    text = normalize_unicode(raw_text)
    text = URL_RE.sub(" ", text)
    text = HANDLE_RE.sub(" ", text)

    # Retain strictly Devanagari script characters and spaces (drops ALL English/Latin & digits)
    text = NON_DEVANAGARI_RE.sub(" ", text)

    if strip_watermarks:
        text = strip_watermark_terms(text)

    text = MULTI_SPACE_RE.sub(" ", text).strip()
    if not text:
        return ""

    tokens = [
        tok
        for tok in text.split(" ")
        if is_meaningful_marathi_token(tok, remove_stopwords=remove_stopwords)
    ]
    return " ".join(tokens)


def devanagari_char_ratio(text: str) -> float:
    """Return fraction of alphabetic/Devanagari characters that are Devanagari."""
    if not text:
        return 0.0
    total = len(ALPHA_OR_DEVA_RE.findall(text))
    if total == 0:
        return 0.0
    deva = len(DEVANAGARI_CHAR_RE.findall(text))
    return round(deva / total, 4)


def devanagari_safe_tokenize(text: str) -> List[str]:
    """Whitespace tokenizer that keeps Devanagari words & matras intact."""
    if not text:
        return []
    return [tok for tok in text.split() if tok]
