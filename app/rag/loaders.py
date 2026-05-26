from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader


SUPPORTED_EXTS = {".pdf", ".docx", ".txt", ".md", ".html", ".htm", ".csv"}


def load_text(path: str | Path) -> str:
    """Load a file and return its full plain text contents."""
    p = Path(path)
    ext = p.suffix.lower()

    if ext == ".pdf":
        reader = PdfReader(str(p))
        parts: list[str] = []
        for page in reader.pages:
            try:
                parts.append(page.extract_text() or "")
            except Exception:
                continue
        return "\n\n".join(parts)

    if ext == ".docx":
        doc = DocxDocument(str(p))
        return "\n".join(par.text for par in doc.paragraphs)

    if ext in {".html", ".htm"}:
        soup = BeautifulSoup(p.read_text(encoding="utf-8", errors="ignore"), "html.parser")
        for s in soup(["script", "style"]):
            s.decompose()
        return soup.get_text(separator="\n")

    # txt, md, csv, anything else readable as text
    return p.read_text(encoding="utf-8", errors="ignore")


def is_supported(filename: str) -> bool:
    return Path(filename).suffix.lower() in SUPPORTED_EXTS
