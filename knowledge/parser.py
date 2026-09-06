"""Parse arbitrary uploaded files into plain text.

Supports: plain text / code, PDF, Word (.docx), Excel (.xlsx),
PowerPoint (.pptx), HTML, JSON/XML/YAML (as text), CSV, ZIP archives
(recursively extracts supported members) and unknown binary types by
heuristic text decoding. Images are skipped with a friendly note.
"""
import io
import os
import re
import zipfile

from PIL import Image


class ParseError(Exception):
    pass


class UnsupportedBinary(ParseError):
    pass


class ImageOnly(ParseError):
    pass


TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".log", ".nfo", ".srt", ".vtt",
    ".json", ".jsonl", ".xml", ".yaml", ".yml", ".toml", ".ini", ".conf",
    ".csv", ".tsv", ".sql", ".tex", ".bib",
    ".py", ".js", ".jsx", ".ts", ".tsx", ".vue", ".java", ".c", ".cpp",
    ".cc", ".h", ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".kt",
    ".swift", ".scala", ".sh", ".bat", ".ps1", ".pl", ".lua", ".r", ".m",
    ".html", ".htm", ".css", ".less", ".scss",
    ".svg", ".graphql", ".proto", ".gradle",
}

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tiff", ".ico", ".heic",
}

OFFICE_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".pptx"}

RESOLVED_MAP = {".html": "HTML", ".htm": "HTML"}

_ILLEGAL = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def _decode(bytes_data: bytes) -> str:
    errors = ["utf-8-sig", "utf-8", "gb18030", "big5", "shift_jis"]
    for enc in errors:
        try:
            return bytes_data.decode(enc)
        except (UnicodeDecodeError, ValueError):
            continue
    return bytes_data.decode("latin-1", errors="replace")


def _printable_ratio(text: str) -> float:
    if not text:
        return 0.0
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    return printable / len(text)


def _strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</(p|div|tr|li|h[1-6]|section|table)>", "\n", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;?", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&quot;", '"', text)
    return text


def _from_plain(bytes_data: bytes, kind: str) -> str:
    text = _decode(bytes_data)
    if kind == "HTML":
        text = _strip_html(text)
    lines = [ln.rstrip() for ln in text.splitlines()]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _from_pdf(bytes_data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(bytes_data))
    parts = []
    for i, page in enumerate(reader.pages, 1):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        if page_text.strip():
            parts.append(f"[第 {i} 页]\n{page_text.strip()}")
    if not parts:
        raise ParseError("PDF 未提取到文本(可能是扫描件,暂不支持OCR)")
    return "\n\n".join(parts)


def _from_docx(bytes_data: bytes) -> str:
    import docx

    doc = docx.Document(io.BytesIO(bytes_data))
    out = []

    def _iter_blocks():
        body = doc.element.body
        for child in body.iterchildren():
            yield child

    for block in _iter_blocks():
        tag = block.tag.split("}")[-1]
        if tag == "p":
            text = block.text or ""
            text = "".join(node.text or "" for node in block.iter() if node.text)
            if text.strip():
                out.append(text.strip())
        elif tag == "tbl":
            from docx.table import Table

            table = Table(block, doc)
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    out.append(" | ".join(cells))
    return "\n".join(out)


def _from_xlsx(bytes_data: bytes) -> str:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(bytes_data), read_only=True, data_only=True)
    parts = []
    for ws in wb.worksheets:
        rows_text = []
        for row in ws.iter_rows(values_only=True):
            vals = ["" if v is None else str(v).strip() for v in row]
            if any(vals):
                rows_text.append("\t".join(vals))
        if rows_text:
            parts.append(f"【工作表: {ws.title}】\n" + "\n".join(rows_text))
    wb.close()
    if not parts:
        raise ParseError("Excel 文件中没有可读取的数据")
    return "\n\n".join(parts)


def _from_pptx(bytes_data: bytes) -> str:
    from pptx import Presentation

    prs = Presentation(io.BytesIO(bytes_data))
    parts = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                t = shape.text_frame.text.strip()
                if t:
                    texts.append(t)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    if any(cells):
                        texts.append(" | ".join(cells))
        if texts:
            parts.append(f"[第 {i} 页]\n" + "\n".join(texts))
    if not parts:
        raise ParseError("PPT 未提取到文本")
    return "\n\n".join(parts)


def _read_csv(bytes_data: bytes) -> str:
    import csv as csv_mod

    text = _decode(bytes_data)
    dialect = "excel"
    rows = []
    try:
        parsed = csv_mod.reader(io.StringIO(text))
        for row in parsed:
            if any(c.strip() for c in row):
                rows.append("\t".join(c.strip() for c in row))
    except Exception:
        return text
    return "\n".join(rows)


def _extract_zip(bytes_data: bytes, source_name: str) -> str:
    out = []
    count = 0
    try:
        zf = zipfile.ZipFile(io.BytesIO(bytes_data))
        for info in zf.infolist():
            ext = os.path.splitext(info.filename)[1].lower()
            if info.is_dir() or info.filename.startswith("__MACOSX"):
                continue
            if ext in IMAGE_EXTENSIONS or ext == ".zip":
                continue
            if info.file_size > 50 * 1024 * 1024:
                continue
            try:
                data = zf.read(info)
                res = _extract_bytes(data, info.filename)
                if res["text"]:
                    out.append(f"===== 压缩包成员: {info.filename} =====\n{res['text']}")
                    count += 1
            except ImageOnly:
                continue
            except UnsupportedBinary:
                continue
            except ParseError:
                continue
            except Exception:
                continue
            if count >= 50:
                break
    except zipfile.BadZipFile:
        raise ParseError("ZIP 文件损坏")
    if not out:
        raise ParseError("压缩包内没有可解析的文档")
    return "\n\n".join(out)


def _extract_bytes(bytes_data: bytes, filename: str) -> dict:
    """Return {'text': str, 'kind': str, 'note': str}."""
    ext = os.path.splitext(filename)[1].lower()

    if ext in IMAGE_EXTENSIONS:
        try:
            Image.open(io.BytesIO(bytes_data)).verify()
        except Exception:
            raise UnsupportedBinary("图像文件无法识别")
        raise ImageOnly("图像文件,请使用支持 OCR 的入口或先转换为文字")

    if ext in OFFICE_EXTENSIONS:
        if ext == ".pdf":
            return {"text": _from_pdf(bytes_data), "kind": "PDF", "note": ""}
        if ext == ".docx":
            return {"text": _from_docx(bytes_data), "kind": "Word", "note": ""}
        if ext == ".xlsx":
            return {"text": _from_xlsx(bytes_data), "kind": "Excel", "note": ""}
        if ext == ".pptx":
            return {"text": _from_pptx(bytes_data), "kind": "PowerPoint", "note": ""}

    if ext == ".zip":
        return {"text": _extract_zip(bytes_data, filename), "kind": "压缩包", "note": "解压后提取多个文件"}

    if ext in {".csv", ".tsv"}:
        return {"text": _read_csv(bytes_data), "kind": "表格", "note": ""}

    if ext in TEXT_EXTENSIONS:
        kind = RESOLVED_MAP.get(ext, os.path.splitext(filename)[1].lstrip(".").upper() or "文本")
        return {"text": _from_plain(bytes_data, kind), "kind": "文本", "note": ""}

    raw = _decode(bytes_data)
    if raw and _printable_ratio(raw) >= 0.92 and _is_text_like(raw):
        return {"text": _from_plain(bytes_data, "TEXT"), "kind": "文本(自动识别)", "note": "未知扩展名,按文本解析"}

    raise UnsupportedBinary("二进制文件,无法提取文本内容")


def _is_text_like(text: str) -> bool:
    sample = text[:4000]
    control = sum(1 for ch in sample if ord(ch) < 32 and ch not in "\n\r\t")
    return control <= max(5, len(sample) * 0.02)


def extract_file(filename: str, bytes_data: bytes) -> dict:
    """Top-level entry. Returns {text, kind, note, chars}."""
    res = _extract_bytes(bytes_data, os.path.basename(filename))
    res["chars"] = len(res["text"])
    return res