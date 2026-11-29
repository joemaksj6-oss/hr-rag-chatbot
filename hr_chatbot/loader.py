"""Document loading and text extraction for DOCX, PDF, Markdown and text files.

Everything is converted to a light Markdown form (`## Heading` lines) so the chunker can
split on structure regardless of the original format.
"""

from __future__ import annotations

import re
from pathlib import Path

SUPPORTED = {".docx", ".pdf", ".md", ".txt"}

# "2. Leave Policy" / "2.1 Sick Leave" / "2.1.3) Something"
NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+([A-Z][^.!?:;]{2,80})$")


def promote_headings(text: str) -> str:
    """Turn plain-text heading lines (typical of PDF extraction) into Markdown headings.

    A line is a heading if it is numbered ("2.1 Sick Leave") or a short ALL-CAPS line.
    Numbering depth sets the level: "2" -> "##", "2.1" -> "###".
    """
    out: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        match = NUMBERED_HEADING.match(line) if line else None
        if match:
            level = min(match.group(1).count(".") + 2, 6)
            out.append("#" * level + " " + line)
        elif line and len(line) <= 60 and line.upper() == line and re.search(r"[A-Z]{3}", line) and not line.isdigit():
            out.append("## " + line.title())
        else:
            out.append(raw)
    return "\n".join(out)


def read_docx(path: Path) -> str:
    import docx  # python-docx

    document = docx.Document(str(path))
    lines: list[str] = []
    # Walk paragraphs and tables in document order.
    body = document.element.body
    paragraphs = {p._p: p for p in document.paragraphs}
    tables = {t._tbl: t for t in document.tables}
    for child in body.iterchildren():
        if child in paragraphs:
            para = paragraphs[child]
            text = para.text.strip()
            if not text:
                lines.append("")
                continue
            style = (para.style.name or "").lower() if para.style is not None else ""
            if style == "title":
                lines.append("# " + text)
            elif style.startswith("heading"):
                digits = "".join(ch for ch in style if ch.isdigit())
                level = int(digits) if digits else 1
                lines.append("#" * min(level + 1, 6) + " " + text)
            elif style.startswith("list"):
                lines.append("- " + text)
            else:
                lines.append(text)
        elif child in tables:
            lines.append("")
            for row in tables[child].rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                lines.append("- " + " | ".join(cells))
            lines.append("")
    return "\n".join(lines)


def read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return promote_headings("\n\n".join(pages))


def read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return read_docx(path)
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix in {".md", ".txt"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        return text if suffix == ".md" else promote_headings(text)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def load_documents(location: str | Path) -> list[tuple[str, str]]:
    """Return [(file_name, extracted_text)] for a file or every supported file in a folder."""
    location = Path(location)
    if not location.exists():
        raise FileNotFoundError(f"No such file or folder: {location}")
    paths = (
        [location]
        if location.is_file()
        else sorted(p for p in location.rglob("*") if p.suffix.lower() in SUPPORTED and not p.name.startswith("~$"))
    )
    if not paths:
        raise FileNotFoundError(f"No supported documents ({', '.join(sorted(SUPPORTED))}) in {location}")
    return [(p.name, read_file(p)) for p in paths]
