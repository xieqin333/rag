"""Split extracted text into overlapping chunks."""
import re

_SEP_PRIORITY = [
    re.compile(r"\n\s*\n"),
    re.compile(r"\n"),
    re.compile(r"[。！？!?]"),
    re.compile(r"[；;]"),
    re.compile(r"[，,]"),
    re.compile(r" "),
]


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def split_into_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Character based recursive splitting with paragraph/sentence awareness."""
    chunk_size = max(50, int(chunk_size or 500))
    overlap = max(0, min(int(overlap or 50), chunk_size // 2))

    text = _clean(text)
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    segments = _recursive_split(text, chunk_size)
    chunks: list[str] = []
    buffer = ""

    for seg in segments:
        if not buffer:
            buffer = seg
            continue
        if len(buffer) + 1 + len(seg) <= chunk_size:
            buffer = buffer + "\n" + seg if seg.strip() else buffer + seg
            continue
        chunks.append(buffer)
        tail = _take_tail(buffer, overlap)
        buffer = (tail + "\n" if tail else "") + seg

    if buffer.strip():
        chunks.append(buffer)

    merged: list[str] = []
    for c in chunks:
        c = c.strip()
        if not c:
            continue
        if merged and len(merged[-1]) < overlap * 2:
            merged[-1] += "\n" + c
        else:
            merged.append(c)
    return [c for c in merged if c.strip()]


def _recursive_split(text: str, chunk_size: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    for pattern in _SEP_PRIORITY:
        if pattern is _SEP_PRIORITY[0]:
            parts = [p for p in pattern.split(text) if p.strip()]
        else:
            parts = list(pattern.split(text))
            parts = [p for p in parts if p.strip()]
        if len(parts) > 1 and max(len(p) for p in parts) < chunk_size:
            return parts
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def _take_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or not text:
        return ""
    return text[-overlap:].lstrip("\n")