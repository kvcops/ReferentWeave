"""Files in, canonical text plus structure out."""

from __future__ import annotations

import html
import io
import re
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import PurePath

from .text import canonicalize
from .types import Block, Parsed

TEXT_TYPES = {".txt", ".md", ".markdown", ".html", ".htm"}
DOCLING_TYPES = {".docx", ".pptx", ".xlsx"}
SUPPORTED = {".pdf", *TEXT_TYPES, *DOCLING_TYPES}


class ParseError(ValueError):
    """The file cannot be read. The message is shown to the user."""


def parse(name: str, data: bytes, max_pages: int = 2000) -> Parsed:
    ext = PurePath(name).suffix.lower()
    if not data:
        raise ParseError("The file is empty.")
    if ext not in SUPPORTED:
        raise ParseError(f"Files of type {ext or '(none)'} are not supported. Use PDF, Markdown, HTML, text or Office.")
    if data[:1024].lstrip().startswith(b"%PDF-"):  # trust the bytes over the name
        ext = ".pdf"
    elif ext == ".pdf":
        raise ParseError("This file is named .pdf but is not a PDF.")

    if ext == ".pdf":
        parsed = _pdf(data, max_pages)
    elif ext in DOCLING_TYPES:
        if not zipfile.is_zipfile(io.BytesIO(data)):
            raise ParseError(f"This file is named {ext} but is not an Office document.")
        parsed = _docling(name, data)
    else:
        raw = _decode(data)
        if ext in (".html", ".htm"):
            parsed = markdown(_html_to_markdown(raw))
            # The page's own title comes first: the top heading is often the site or a menu.
            if t := re.search(r"(?is)<title[^>]*>(.*?)</title>", raw[:100_000]):
                own = canonicalize(" ".join(html.unescape(t.group(1)).split()))[:200]
                if not parsed.title or (len(own) > 3 and own.lower() not in _NO_TITLE):
                    parsed.title = own
        else:
            parsed = markdown(raw, strict=ext != ".txt")
            if not parsed.title and (t := re.search(r"(?m)^(?:Title|Subject):[ \t]+(\S.{2,200})$", parsed.text[:3000])):
                parsed.title = t.group(1).strip()
    if not any(c.isalnum() for c in parsed.text):
        raise ParseError("No readable text was found in this file.")
    label = re.sub(r"[_\s]+", " ", PurePath(name).stem).strip()[:200]
    if not parsed.title:
        parsed.title = label
    elif ext == ".pdf" and _adds(label, parsed.title):
        # "3M COMPANY" is on the cover of every yearly report. "3M 2018 10K" says which one.
        parsed.title = f"{parsed.title} ({label})"
    return parsed


def _adds(label: str, title: str) -> bool:
    """True if a file name tells something readable that the title does not."""
    toks = re.findall(r"[A-Za-z0-9]+", label.lower())
    telling = {t for t in toks if (t.isalpha() and len(t) > 2) or re.fullmatch(r"(?:19|20)\d\d|\d{1,2}[a-z]{1,2}", t)}
    known = set(re.findall(r"[a-z0-9]+", title.lower()))
    return len(telling) >= max(2, 0.6 * len(toks)) and not telling <= known


def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", "replace")
    if b"\x00" in data[:4096]:
        raise ParseError("This looks like a binary file, not text.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


# ------------------------------------------------------------------ Markdown

_HEADING = re.compile(r"(#{1,6})[ \t]+(\S.*)")
_FENCE = re.compile(r"[ \t]*(`{3,}|~{3,})")
_UNDERLINE = re.compile(r"[ \t]{0,3}(=+|-{2,})[ \t]*$")
_FRONT = re.compile(r"\A---[ \t]*\n(.{0,4000}?)\n(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.DOTALL)
_NO_TITLE = frozenset("home index untitled document page welcome main".split()) | {"untitled document", "home page"}
_LIST = re.compile(r"[ \t]*(?:[-*+\u2022]|\d{1,3}[.)])[ \t]+\S")
_TABLE = re.compile(r"[ \t]*\|.*\|[ \t]*$")


def markdown(raw: str, strict: bool = True) -> Parsed:
    """Split Markdown or plain text into blocks. ``strict=False`` ignores ``#`` headings."""
    text = canonicalize(raw)
    blocks: list[Block] = []
    kind, start, end, fence = "", 0, 0, ""

    def flush() -> None:
        nonlocal kind
        if kind:
            blocks.append(Block(kind, start, end))  # type: ignore[arg-type]
        kind = ""

    pos, front = 0, _FRONT.match(text) if strict else None
    for line in text.split("\n"):
        a, b = pos, pos + len(line)
        pos = b + 1
        if front and a < front.end():
            continue  # settings of the file, not content
        mark = _FENCE.match(line)
        if fence:
            end = b
            if mark and mark.group(1).startswith(fence):
                fence = ""
                flush()
            continue
        if mark and strict:
            flush()
            kind, start, end, fence = "code", a, b, mark.group(1)
            continue
        if not line.strip():
            if kind == "list":  # loose lists keep going if the next line is an item
                continue
            flush()
            continue
        if strict and (h := _HEADING.match(line)):
            flush()
            blocks.append(Block("heading", a, b, len(h.group(1))))
            continue
        if strict and kind == "text" and "\n" not in text[start:end] and (u := _UNDERLINE.match(line)):
            kind = ""  # a title with a line of === or --- below it
            blocks.append(Block("heading", start, b, 1 if u.group(1)[0] == "=" else 2))
            continue
        want = "table" if _TABLE.match(line) else "list" if _LIST.match(line) else ""
        if kind == "list" and not want and (line[:1].isspace() or end + 1 == a):
            want = "list"  # wrapped item
        want = want or "text"
        if kind != want:
            flush()
            kind, start = want, a
        end = b
    flush()
    title = ""
    first = next((x for x in blocks if x.kind == "heading"), None)
    if first and first.level == 1:
        title = text[first.start : first.end].split("\n")[0].strip("# \t")[:200]
    if front and (t := re.search(r"(?m)^title:[ \t]*[\"']?(.+?)[\"']?[ \t]*$", front.group(1))):
        title = t.group(1)[:200]
    return Parsed(text, blocks, title)


class _Html(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "template", "svg", "nav", "footer", "head", "iframe"})
    _BREAK = frozenset(
        {"p", "div", "section", "article", "ul", "ol", "table", "blockquote", "main", "header", "figure"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0
        self.pre = 0
        self.row: list[str] | None = None
        self.rows = 0

    def handle_starttag(self, tag: str, attrs: object) -> None:
        if tag in self._SKIP:
            self.skip += 1
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag == "br":
            self.out.append("\n" if self.row is None else " ")
        elif tag == "pre":
            self.pre += 1
            self.out.append("\n\n```\n")
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.row.append("")
        elif tag in self._BREAK and self.row is None:
            self.out.append("\n\n")
            if tag == "table":
                self.rows = 0

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag == "pre":
            self.pre = max(0, self.pre - 1)
            self.out.append("\n```\n\n")
        elif tag == "tr" and self.row is not None:
            cells = [" ".join(c.split()).replace("|", "/") for c in self.row]
            self.row = None
            if any(cells):
                self.out.append("\n| " + " | ".join(cells) + " |")
        elif (tag in self._BREAK or re.fullmatch(r"h[1-6]", tag)) and self.row is None:
            self.out.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self.skip:
            return
        if self.row is not None:
            if self.row:
                self.row[-1] += data
        elif self.pre:
            self.out.append(data)
        else:
            self.out.append(re.sub(r"\s+", " ", data))


def _html_to_markdown(raw: str) -> str:
    # <head> is skipped as a unit; an unclosed one must not swallow the page.
    raw = re.sub(r"(?is)<head\b.*?</head>", "", raw)
    raw = re.sub(r"(?i)</?head\b[^>]*>", "", raw)
    p = _Html()
    p.feed(raw)
    p.close()
    lines = [x for x in "".join(p.out).split("\n") if x.strip() not in ("-", "#", "##", "###", "####")]
    return "\n".join(line.strip() if not line.startswith("    ") else line for line in lines)


# ----------------------------------------------------------------------- PDF


def _pdf(data: bytes, max_pages: int) -> Parsed:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as e:
        locked = "password" in str(e).lower()
        raise ParseError("This PDF is password protected." if locked else "This PDF is damaged.") from e
    try:
        n = len(pdf)
        if n == 0:
            raise ParseError("This PDF has no pages.")
        if n > max_pages:
            raise ParseError(f"This PDF has {n} pages. The limit is {max_pages}.")
        pages, warnings, biggest = [], [], ""
        for i in range(n):
            try:
                page = pdf[i]
                tp = page.get_textpage()
                pages.append(canonicalize(tp.get_text_bounded()))
                if i == 0:
                    biggest = _largest_text(tp)
                tp.close()
                page.close()
            except pdfium.PdfiumError:
                pages.append("")
                warnings.append(f"Page {i + 1} could not be read.")
        meta = (pdf.get_metadata_dict().get("Title") or "").strip()
    finally:
        pdf.close()

    empty = sum(len(p.strip()) < 20 for p in pages)
    if empty == n or empty > 0.5 * n:
        try:
            out = _docling("scan.pdf", data)
            out.pages = n
            return out
        except ParseError as e:
            if empty == n:
                raise ParseError("This PDF is a scan without a text layer. Install the 'docling' extra for OCR.") from e
    if empty:
        warnings.append(f"{empty} of {n} pages have little or no text. They may be scanned images.")

    pages = _drop_running_lines(pages)
    blocks: list[Block] = []
    text = ""
    for i, page in enumerate(pages, 1):
        for kind, body in _reflow(page):
            # A sentence cut by the page break continues the previous block.
            prev = blocks[-1] if blocks else None
            if (
                prev is not None and prev.kind == kind == "text" and prev.page == i - 1
                and text[-1] not in ".!?:;\"\u201d)" and body[:1].islower()
            ):  # fmt: skip
                if text.endswith("-") and text[-2:-1].isalpha():
                    text = text[:-1] + body
                else:
                    text += " " + body
                blocks[-1] = Block("text", prev.start, len(text), 0, prev.page)
                continue
            text += "\n\n" if text else ""
            blocks.append(Block(kind, len(text), len(text) + len(body), 2 if kind == "heading" else 0, i))  # type: ignore[arg-type]
            text += body
    title = (
        meta
        if 3 < len(meta) < 200
        and sum(c.isalpha() for c in meta) > 0.4 * len(meta)
        and not _COVER.search(meta)
        and not re.search(r"\.(docx?|pdf|tex|indd)$|^untitled|^microsoft", meta, re.I)
        else biggest
    )
    junk = sum(
        not (c.isalnum() or c.isspace() or c in ".,;:!?()[]'\"-%$/&+*=<>\u2013\u2014\u2018\u2019\u201c\u201d")
        for c in text
    )
    if text and junk / len(text) > 0.3:
        warnings.append("Much of the text looks garbled. The PDF may use a broken font encoding.")
    return Parsed(text, blocks, title, n, warnings)


_COVER = re.compile(
    r"^\W*(?:united states|form\b|securities and exchange|washington|table of contents|mark one|"
    r"(?:annual|quarterly|transition) report pursuant|indicate by)",
    re.IGNORECASE,
)


def _largest_text(tp) -> str:
    """The words in the largest print on the first page: nearly always the title."""
    import ctypes

    from pypdfium2 import raw

    runs: list[tuple[float, str]] = []
    box, fresh = raw.FS_RECTF(), True  # fresh: at the start of a visual line
    for i in range(min(tp.count_chars(), 4000)):
        c = chr(raw.FPDFText_GetUnicode(tp.raw, i))
        if c.isspace() or not c.isprintable():
            fresh |= c in "\r\n"
            if runs:
                runs[-1] = (runs[-1][0], runs[-1][1] + " ")
            continue
        raw.FPDFText_GetLooseCharBox(tp.raw, i, ctypes.byref(box))
        size = round(abs(box.top - box.bottom), 1)
        last = runs[-1][0] if runs else 0.0
        # Small capitals mix two sizes inside one line.
        same = abs(last - size) < 0.6 or (not fresh and 0.7 * last < size < last)
        fresh = False
        if runs and same:
            runs[-1] = (runs[-1][0], runs[-1][1] + c)
        else:
            runs.append((size, c))
    found = [(s, " ".join(canonicalize(t).split())) for s, t in runs]
    found = [(s, t) for s, t in found if 8 <= len(t) <= 200 and sum(c.isalpha() for c in t) > 0.6 * len(t)]
    found = [x for x in found if not _COVER.search(x[1])]
    if not found:
        return ""
    size, text = max(found, key=lambda x: x[0])
    usual = Counter({s: 0 for s, _ in runs})
    for s, t in runs:
        usual[s] += len(t)
    return text if size > 1.15 * usual.most_common(1)[0][0] else ""


def _drop_running_lines(pages: list[str]) -> list[str]:
    """Remove headers, footers and page numbers repeated across pages."""
    if len(pages) < 3:
        return pages

    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip().lower())

    edges = Counter()
    for p in pages:
        lines = [x for x in p.split("\n") if x.strip()]
        edges.update({key(x) for x in lines[:2] + lines[-2:]})
    repeated = {k for k, c in edges.items() if c >= max(3, 0.5 * len(pages)) and len(k) < 120}
    out = []
    for p in pages:
        lines = p.split("\n")
        filled = [i for i, x in enumerate(lines) if x.strip()]
        drop = {i for i in filled[:2] + filled[-2:] if key(lines[i]) in repeated}
        out.append("\n".join(x for i, x in enumerate(lines) if i not in drop))
    return out


_SECTION = re.compile(
    r"(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.|[A-Z]\.|Chapter \d+|Appendix [A-Z])\s+[A-Z][^.!?]{2,80}$"
)


def _reflow(page: str) -> list[tuple[str, str]]:
    """Rebuild paragraphs from visual lines, joining words hyphenated at line ends."""
    lines = [x.strip() for x in page.split("\n")]
    width = sorted(len(x) for x in lines if x)[int(0.8 * sum(bool(x) for x in lines))] if any(lines) else 0
    out: list[tuple[str, str]] = []
    cur, kind = "", "text"

    def flush() -> None:
        nonlocal cur, kind
        if cur:
            out.append((kind, cur))
        cur, kind = "", "text"

    for i, line in enumerate(lines):
        if not line:
            flush()
            continue
        following = next((x for x in lines[i + 1 :] if x), "")
        short = len(line) < 90 and line[-1] not in ".,;:" and len(line.split()) <= 12
        loud = line.isupper() and sum(c.isalpha() for c in line) >= 4 and not re.search(r"[<>=@|{}\\]", line)
        if (
            short and (_SECTION.match(line) or loud) and (not cur or cur[-1] in ".!?:")
            and (not following or not following[0].islower())
        ):  # fmt: skip
            flush()
            out.append(("heading", line))
            continue
        if _LIST.match(line):
            flush()
            kind = "list"
        if not cur:
            cur = line
        elif cur.endswith("-") and cur[-2:-1].isalpha() and line[0].islower():
            cur = cur[:-1] + line
        else:
            cur += " " + line
        # A clearly short last line that ends a sentence closes the paragraph.
        if line[-1] in ".!?" and len(line) < 0.75 * width:
            flush()
    flush()
    return out


# ------------------------------------------------------------------- Docling


def _docling(name: str, data: bytes) -> Parsed:
    try:
        from docling.datamodel.base_models import ConversionStatus, DocumentStream
        from docling.document_converter import DocumentConverter
    except ImportError as e:
        raise ParseError("Office files and scans need the 'docling' extra: uv sync --extra docling") from e
    try:
        res = DocumentConverter().convert(DocumentStream(name=name, stream=io.BytesIO(data)), raises_on_error=False)
    except Exception as e:
        raise ParseError(f"Docling could not read this file ({type(e).__name__}).") from e
    if res.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        raise ParseError("Docling could not read this file.")
    parsed = markdown(html.unescape(res.document.export_to_markdown()))
    if res.status == ConversionStatus.PARTIAL_SUCCESS:
        parsed.warnings.append("Only part of this file could be read.")
    return parsed
