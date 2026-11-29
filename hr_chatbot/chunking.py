"""Parent-child chunking.

* Parent chunk = a whole policy section (up to ~parent_max_words). This is what the LLM reads,
  so it gets complete rules, exceptions and numbers.
* Child chunk = a small window of sentences inside a parent (~child_words, with overlap). These are
  what gets embedded and searched, because small chunks match questions precisely.

Every child stores its parent_id, so a hit on a child can be expanded to its full parent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
# Split after . ! ? before a capital/digit, but not after "Rs." or "No."
SENTENCE_SPLIT = re.compile(r"(?<!\bRs)(?<!\bNo)(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass
class Parent:
    id: str
    source: str
    section: str
    text: str


@dataclass
class Child:
    id: str
    parent_id: str
    source: str
    section: str
    text: str

    @property
    def embed_text(self) -> str:
        """Text that is embedded: the section path gives each small chunk its context."""
        return f"{self.section}: {self.text}"


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "doc"


def split_sections(text: str):
    """Yield (section_path, body) for each heading section of Markdown-ish text."""
    path: list[tuple[int, str]] = []
    body: list[str] = []
    current = "Introduction"

    def flush():
        content = "\n".join(body).strip()
        if content:
            yield current, content

    for line in text.splitlines():
        match = HEADING_RE.match(line)
        if match:
            yield from flush()
            body.clear()
            level, title = len(match.group(1)), match.group(2).strip()
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, title))
            shown = [t for lvl, t in path if lvl > 1] or [title]  # drop the document title
            current = " > ".join(shown)
        elif line.lstrip().startswith(">"):
            continue  # blockquote notes are not policy content
        else:
            body.append(line)
    yield from flush()


def sentence_units(text: str) -> list[str]:
    units: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(("-", "*")):
            units.append(line.lstrip("-* ").strip())
        else:
            units.extend(s.strip() for s in SENTENCE_SPLIT.split(line) if s.strip())
    return units


def _pack_paragraphs(paragraphs: list[str], max_words: int) -> list[str]:
    """Group paragraphs into parents of at most max_words; split oversized paragraphs by sentence."""
    pieces: list[str] = []
    for para in paragraphs:
        if len(para.split()) <= max_words:
            pieces.append(para)
        else:
            current, count = [], 0
            for unit in sentence_units(para):
                words = len(unit.split())
                if current and count + words > max_words:
                    pieces.append("\n".join(current))
                    current, count = [], 0
                current.append(unit)
                count += words
            if current:
                pieces.append("\n".join(current))
    parents, current, count = [], [], 0
    for piece in pieces:
        words = len(piece.split())
        if current and count + words > max_words:
            parents.append("\n\n".join(current))
            current, count = [], 0
        current.append(piece)
        count += words
    if current:
        parents.append("\n\n".join(current))
    return parents


def child_windows(units: list[str], size: int, overlap: int) -> list[str]:
    """Sliding windows of whole sentences: ~size words each, repeating up to `overlap` words."""
    windows: list[str] = []
    current: list[str] = []
    count = 0
    for unit in units:
        words = len(unit.split())
        if current and count + words > size:
            windows.append(" ".join(current))
            keep: list[str] = []
            kept = 0
            for previous in reversed(current):
                w = len(previous.split())
                if kept + w > overlap:
                    break
                keep.insert(0, previous)
                kept += w
            current, count = keep, kept
        current.append(unit)
        count += words
    if current:
        windows.append(" ".join(current))
    return windows


def chunk_document(source: str, text: str, parent_max_words: int = 400,
                   child_words: int = 50, child_overlap: int = 12) -> tuple[list[Parent], list[Child]]:
    parents: list[Parent] = []
    children: list[Child] = []
    slug = slugify(source)
    for section, body in split_sections(text):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        for parent_text in _pack_paragraphs(paragraphs, parent_max_words):
            parent = Parent(f"{slug}-p{len(parents) + 1:03d}", source, section, parent_text)
            parents.append(parent)
            for window in child_windows(sentence_units(parent_text), child_words, child_overlap):
                children.append(Child(f"{parent.id}-c{len(children) + 1:04d}", parent.id, source, section, window))
    return parents, children


def chunk_documents(documents: list[tuple[str, str]], **kwargs) -> tuple[list[Parent], list[Child]]:
    all_parents: list[Parent] = []
    all_children: list[Child] = []
    for source, text in documents:
        parents, children = chunk_document(source, text, **kwargs)
        all_parents.extend(parents)
        all_children.extend(children)
    return all_parents, all_children
