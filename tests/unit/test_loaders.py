import pytest

from ingest.loaders import LoaderError, html_to_text, load_path, load_pdf, load_text, load_url


def make_pdf(text: str) -> bytes:
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        "",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    stream = f"BT /F1 18 Tf 20 100 Td ({text}) Tj ET"
    objs[3] = f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


def test_html_to_text_drops_scripts_and_styles():
    html = "<html><style>p{color:red}</style><body><h1>Title</h1><script>alert(1)</script><p>Body text</p></body></html>"
    assert html_to_text(html) == "Title Body text"


def test_load_text_and_missing_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello world", encoding="utf-8")
    assert load_text(f) == "hello world"
    with pytest.raises(LoaderError):
        load_text(tmp_path / "missing.txt")


def test_load_path_dispatches_on_suffix(tmp_path):
    (tmp_path / "p.html").write_text("<p>from html</p>", encoding="utf-8")
    (tmp_path / "n.md").write_text("# markdown", encoding="utf-8")
    (tmp_path / "d.pdf").write_bytes(make_pdf("hello pdf world"))
    assert load_path(tmp_path / "p.html") == "from html"
    assert load_path(tmp_path / "n.md") == "# markdown"
    assert "hello pdf world" in load_path(tmp_path / "d.pdf")


def test_pdf_text_extraction(tmp_path):
    f = tmp_path / "doc.pdf"
    f.write_bytes(make_pdf("refund policy thirty days"))
    assert "refund policy thirty days" in load_pdf(f)


def test_malformed_pdf_raises_loader_error(tmp_path):
    f = tmp_path / "bad.pdf"
    f.write_bytes(b"this is not a pdf")
    with pytest.raises(LoaderError):
        load_pdf(f)


def test_load_url_with_injected_fetcher():
    def fetch(url, timeout):
        return "text/html; charset=utf-8", "<h1>Hi</h1><p>there</p>"

    assert load_url("https://example.test", fetch=fetch) == "Hi there"
    assert load_url("https://example.test/a.txt", fetch=lambda u, t: ("text/plain", "raw body")) == "raw body"


def test_load_url_failures_become_loader_errors():
    def boom(url, timeout):
        raise TimeoutError("slow")

    with pytest.raises(LoaderError):
        load_url("https://example.test", fetch=boom)
    with pytest.raises(LoaderError):
        load_url("https://example.test", fetch=lambda u, t: ("text/html", "<script>x</script>"))
