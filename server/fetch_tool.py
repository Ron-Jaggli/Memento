"""
fetch_tool.py – FastMCP server that reads web pages and PDFs as text
---------------------------------------------------------------------
* fetch(url, max_chars?, start?)

Lightweight alternative to the headless-browser crawler: plain HTTP GET,
main-content extraction with trafilatura, PDF text via pypdf. Long pages are
returned in windows; call again with `start` to continue reading.
"""

import io

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("fetch")

BROWSER_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/130.0 Safari/537.36")
# Some sites (e.g. Wikipedia) reject anonymous browser UAs but accept an honest bot UA.
BOT_UA = "memento-agent/0.2 (+https://github.com/Agent-on-the-Fly/Memento) httpx"


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join(f"[page {i + 1}]\n{(p.extract_text() or '').strip()}" for i, p in enumerate(reader.pages))


def _html_text(html: str, url: str) -> str:
    import trafilatura

    text = trafilatura.extract(html, url=url, output_format="markdown", include_links=False,
                               include_tables=True, favor_recall=True)
    if text:
        meta = trafilatura.extract_metadata(html)
        title = getattr(meta, "title", None) if meta else None
        return f"# {title}\n\n{text}" if title else text
    # fallback: strip tags
    from html.parser import HTMLParser

    class _P(HTMLParser):
        def __init__(self):
            super().__init__()
            self.out, self.skip = [], 0

        def handle_starttag(self, tag, attrs):
            self.skip += tag in ("script", "style", "noscript")

        def handle_endtag(self, tag):
            self.skip -= tag in ("script", "style", "noscript") and self.skip > 0

        def handle_data(self, d):
            if not self.skip and d.strip():
                self.out.append(d.strip())

    p = _P()
    p.feed(html)
    return "\n".join(p.out)


@mcp.tool()
async def fetch(url: str, max_chars: int = 12000, start: int = 0) -> str:
    """Download a web page (or PDF) and return its readable text as Markdown.

    Args:
        url: http(s) URL to read.
        max_chars: Max characters to return (default 12000).
        start: Character offset to start from, to continue reading a long page.
    """
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
            r = await client.get(url, headers={"User-Agent": BROWSER_UA})
            if r.status_code in (403, 429):
                r = await client.get(url, headers={"User-Agent": BOT_UA})
    except httpx.HTTPError as e:
        return f"ERROR fetching {url}: {type(e).__name__}: {e}"
    if r.status_code >= 400:
        return f"ERROR fetching {url}: HTTP {r.status_code}"

    ctype = r.headers.get("content-type", "").lower()
    try:
        if "pdf" in ctype or url.lower().endswith(".pdf"):
            text = _pdf_text(r.content)
        elif "html" in ctype or "xml" in ctype or not ctype:
            text = _html_text(r.text, str(r.url))
        elif ctype.startswith("text/") or "json" in ctype:
            text = r.text
        else:
            return f"ERROR: {url} is {ctype}, not a readable page"
    except Exception as e:
        return f"ERROR extracting {url}: {type(e).__name__}: {e}"

    total = len(text)
    max_chars = max(500, min(int(max_chars), 50000))
    chunk = text[start:start + max_chars]
    footer = ""
    if start + max_chars < total:
        footer = f"\n\n[showing chars {start}-{start + len(chunk)} of {total}; call fetch with start={start + max_chars} for more]"
    return f"URL: {r.url}\n\n{chunk}{footer}" if chunk else f"URL: {r.url}\n\n(no readable text)"


if __name__ == "__main__":
    mcp.run(transport="stdio")
