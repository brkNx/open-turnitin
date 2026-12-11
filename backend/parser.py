"""Document ingestion, normalization, sentence splitting, and exclusion masks."""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

from pypdf import PdfReader

_WORD_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)
_SENTENCE_RE = re.compile(r"[^\n.!?]+(?:[.!?]+(?=\s|$)|\n|$)", re.UNICODE)
_QUOTE_RE = re.compile(r'(?:"[^"\n]{15,2000}"|“[^”\n]{15,2000}”|«[^»\n]{15,2000}»)')
_BIB_RE = re.compile(
    r"(?im)^[ \t]*(?:references|bibliography|works\s+cited|kaynak[cç]a|kaynaklar)[ \t]*:?\s*$"
)


def extract_text(
    filename: str | None = None,
    content_bytes: bytes | None = None,
    raw_text: str | None = None,
) -> str:
    """Extract normalized plain text from uploaded PDF/DOCX/TXT bytes or raw text."""
    if raw_text and raw_text.strip():
        return normalize_text(raw_text)

    if not content_bytes:
        return ""

    ext = ""
    if filename and "." in filename:
        ext = filename.rsplit(".", 1)[-1].lower()

    if ext == "pdf":
        reader = PdfReader(io.BytesIO(content_bytes))
        pages = [(page.extract_text() or "") for page in reader.pages]
        return normalize_text("\n\n".join(pages))

    if ext == "docx":
        return normalize_text(_extract_docx_text(content_bytes))

    return normalize_text(content_bytes.decode("utf-8", errors="replace"))


def _extract_docx_text(content_bytes: bytes) -> str:
    """Parse DOCX word/document.xml using stdlib zipfile + ElementTree."""
    with zipfile.ZipFile(io.BytesIO(content_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p"):
            runs = [
                t.text
                for t in elem.iter()
                if t.tag.endswith("}t") and t.text
            ]
            line = "".join(runs).strip()
            if line:
                paragraphs.append(line)
    return "\n\n".join(paragraphs)


def normalize_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines while preserving offsets."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Return lowercase word tokens with exact character (start, end) offsets."""
    tokens: list[tuple[str, int, int]] = []
    for match in _WORD_RE.finditer(text):
        word = match.group(0).lower().replace("’", "'")
        tokens.append((word, match.start(), match.end()))
    return tokens


def split_sentences(text: str) -> list[dict[str, Any]]:
    """Split text into sentences with exact character offsets and word counts."""
    sentences: list[dict[str, Any]] = []
    for match in _SENTENCE_RE.finditer(text):
        raw = match.group(0)
        stripped = raw.strip()
        if not stripped:
            continue
        lead_ws = len(raw) - len(raw.lstrip())
        trail_ws = len(raw) - len(raw.rstrip())
        start = match.start() + lead_ws
        end = match.end() - trail_ws
        words = _WORD_RE.findall(stripped)
        if not words:
            continue
        sentences.append(
            {
                "start": start,
                "end": end,
                "text": text[start:end],
                "word_count": len(words),
            }
        )
    return sentences


def compute_exclusion_ranges(
    text: str,
    exclude_quotes: bool = False,
    exclude_bibliography: bool = False,
) -> list[tuple[int, int]]:
    """Identify quoted passages and trailing bibliography/reference sections to exclude."""
    ranges: list[tuple[int, int]] = []
    if exclude_quotes:
        for m in _QUOTE_RE.finditer(text):
            ranges.append((m.start(), m.end()))

    if exclude_bibliography and len(text) > 0:
        cutoff = int(len(text) * 0.6)
        for m in _BIB_RE.finditer(text):
            if m.start() >= cutoff:
                ranges.append((m.start(), len(text)))
                break

    if not ranges:
        return []

    ranges.sort()
    merged: list[tuple[int, int]] = [ranges[0]]
    for start, end in ranges[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def is_excluded(start: int, end: int, exclusions: list[tuple[int, int]]) -> bool:
    """Return True if [start, end) overlaps any exclusion interval."""
    for ex_start, ex_end in exclusions:
        if start < ex_end and end > ex_start:
            return True
    return False
