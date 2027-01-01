import zlib

import pytest

from referentweave.parse import ParseError, markdown, parse


def pdf(pages, encrypt=False):
    """A minimal real PDF. Each page is a list of lines."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        body = "BT /F1 11 Tf 72 740 Td 14 TL " + " ".join(f"({x}) Tj T*" for x in lines) + " ET"
        data = zlib.compress(body.encode("latin-1"))
        objs.append((f"<< /Length {len(data)} /Filter /FlateDecode >>\nstream\n", data, "\nendstream"))
        kids.append(len(objs) + 1)
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objs)} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
    objs[1] = f"<< /Type /Pages /Count {len(kids)} /Kids [{' '.join(f'{k} 0 R' for k in kids)}] >>"
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        raw = o.encode() if isinstance(o, str) else o[0].encode() + o[1] + o[2].encode()
        out += f"{i} 0 obj\n".encode() + raw + b"\nendobj\n"
    at = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    return out + f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{at}\n%%EOF".encode()


def texts(p, kind=None):
    return [p.text[b.start : b.end] for b in p.blocks if kind in (None, b.kind)]


def test_pdf_paragraphs_hyphens_page_breaks_and_running_headers():
    page = lambda n, *body: ["ACME ANNUAL REPORT", *body, f"Page {n}"]  # noqa: E731
    p = parse("r.pdf", pdf([
        page(1, "1. Introduction", "Project Odyssey was launched by the aero-", "space division and it"),
        page(2, "was delayed by six months.", "", "A second paragraph on this page is here."),
        page(3, "The third page closes the whole report."),
    ]))  # fmt: skip
    assert p.pages == 3
    assert "aerospace division and it was delayed by six months." in p.text
    assert "ACME ANNUAL" not in p.text and "Page 2" not in p.text
    assert texts(p, "heading") == ["1. Introduction"]
    assert p.blocks[-1].page == 3


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("a.pdf", b"", "empty"),
        ("a.pdf", b"hello", "not a PDF"),
        ("a.pdf", b"%PDF-1.4 broken", "damaged"),
        ("a.exe", b"MZ", "not supported"),
        ("noext", b"abc", "not supported"),
        ("a.txt", b"a\x00\x01b", "binary"),
        ("a.md", b" \n\n \n", "No readable text"),
        ("a.md", b"--- *** ---", "No readable text"),
        ("a.docx", b"not a zip", "not an Office"),
    ],
)
def test_bad_files_give_a_clear_message(name, data, message):
    with pytest.raises(ParseError, match=message):
        parse(name, data)


def test_scan_without_ocr_and_page_limit(monkeypatch):
    import builtins

    real = builtins.__import__

    def no_docling(name, *a, **k):
        if name.startswith("docling"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_docling)
    with pytest.raises(ParseError, match="scan without a text layer"):
        parse("scan.pdf", pdf([[""], [""]]))
    with pytest.raises(ParseError, match="limit is 2"):
        parse("long.pdf", pdf([["Some words on a page"]] * 3), max_pages=2)


def test_pdf_with_wrong_extension_is_read_as_pdf():
    assert "Hello there" in parse("x.txt", pdf([["Hello there, this is a page of text."]])).text


@pytest.mark.parametrize("enc", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_encodings(enc):
    assert "caf\u00e9" in parse("a.txt", "Le caf\u00e9 est bon.".encode(enc)).text


def test_markdown_blocks():
    p = markdown(
        "# T\n\npara one\nsame para\n\n- a\n- b\n  more b\n\n"
        "| x | y |\n|---|---|\n| 1 | 2 |\n\n```py\n# no heading\n\nx\n```\nend"
    )
    assert [b.kind for b in p.blocks] == ["heading", "text", "list", "table", "code", "text"]
    assert p.title == "T"


def test_unclosed_fence_and_plain_text_hashes():
    p = markdown("```\ncode without end\n\nstill code")
    assert [b.kind for b in p.blocks] == ["code"]
    assert markdown("# not a heading", strict=False).blocks[0].kind == "text"


def test_html_drops_scripts_and_keeps_structure():
    raw = (
        "<html><head><title>x</title><style>p{}</style></head><body><nav>Menu</nav><h1>Report &amp; plan</h1>"
        "<p>One <b>bold</b> word.</p><script>alert(1)</script><table><tr><th>A</th><th>B|C</th></tr>"
        "<tr><td>1</td><td><p>2</p></td></tr></table><ul><li>first<li>second</ul></body></html>"
    )
    p = parse("a.html", raw.encode())
    assert p.title == "Report & plan"
    assert "One bold word." in p.text and "alert" not in p.text and "Menu" not in p.text
    assert texts(p, "table") == ["| A | B/C |\n| 1 | 2 |"]
    assert "- first\n- second" in p.text


def test_unclosed_head_does_not_swallow_the_page():
    assert "Hello" in parse("a.html", b"<head><p>Hello world</p>").text


def test_titles_from_html_front_matter_and_underlined_headings():
    assert parse("x.html", b"<html><head><title>Annual  Report &amp; Plan</title></head><p>Body text.</p>").title == (
        "Annual Report & Plan"
    )
    p = parse("x.md", b'---\ntitle: "My Guide"\ntags: a\n---\n\nHello there.\n')
    assert p.title == "My Guide"
    assert [p.text[b.start : b.end] for b in p.blocks] == ["Hello there."]
    p = parse("x.md", b"Big Title\n=========\n\nText.\n\nPart\n----\n\nMore.\n\nend\n\n---\n\nlast\n")
    assert p.title == "Big Title"
    assert [(b.kind, b.level) for b in p.blocks][:4] == [("heading", 1), ("text", 0), ("heading", 2), ("text", 0)]


@pytest.mark.parametrize(
    ("label", "title", "adds"),
    [
        ("3M 2018 10K", "3M COMPANY", True),
        ("1810.04805", "BERT: Pre-training", False),
        ("scan 001", "Lease", False),
        ("bert pre training", "BERT: Pre-training", False),
        ("a3f9c2e1-77b0-4c1d", "Lease", False),
    ],
)
def test_file_name_joins_the_title_only_when_it_says_more(label, title, adds):
    from referentweave.parse import _adds

    assert _adds(label, title) is adds


@pytest.mark.parametrize(
    ("name", "data", "title"),
    [
        ("a.html", "<title>Write-Ahead Logging</title><h1>1. Overview</h1><p>x y</p>", "Write-Ahead Logging"),
        ("a.html", "<title>Untitled</title><h1>Lease</h1><p>x y</p>", "Lease"),
        ("2.txt", "The Project\n\nTitle: Pride and Prejudice\n\nAuthor: J\n", "Pride and Prejudice"),
    ],
)
def test_the_most_telling_title_wins(name, data, title):
    assert parse(name, data.encode()).title == title


def test_symbol_font_bullets_and_empty_list_items():
    p = parse("a.html", "<ul><li></li><li>\uf0b7 Revenue rose</li><li> </li></ul><h2></h2>".encode())
    assert p.text.split("\n")[-1].endswith("\u2022 Revenue rose") and "-\n" not in p.text
