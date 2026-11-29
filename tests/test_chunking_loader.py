from pathlib import Path

from hr_chatbot.chunking import chunk_document, child_windows
from hr_chatbot.loader import load_documents, promote_headings

DATA = Path(__file__).resolve().parent.parent / "data"


def test_every_child_points_to_an_existing_parent(chunks):
    parents, children = chunks
    ids = {p.id for p in parents}
    assert children and parents
    assert all(c.parent_id in ids for c in children)
    assert len(children) > len(parents)  # children are the smaller units


def test_children_are_small_and_parents_are_whole_sections(chunks):
    parents, children = chunks
    assert max(len(c.text.split()) for c in children) <= 100
    sick = next(p for p in parents if p.section.endswith("2.2 Sick Leave"))
    assert "12 days" in sick.text and "medical certificate" in sick.text  # full rule in one parent


def test_child_embed_text_carries_section_context(chunks):
    _, children = chunks
    child = next(c for c in children if "Notice Period" in c.section)
    assert child.embed_text.startswith(child.section + ": ")


def test_long_section_is_split_into_multiple_parents_and_children():
    text = "## Big\n\n" + " ".join(f"Sentence number {i} is here." for i in range(300))
    parents, children = chunk_document("big.md", text, parent_max_words=100, child_words=30, child_overlap=8)
    assert len(parents) >= 3
    assert all(len(p.text.split()) <= 110 for p in parents)
    assert len(children) > len(parents)


def test_child_windows_overlap_and_cover_everything():
    units = [f"Unit {i} has five words." for i in range(10)]  # 5 words each
    windows = child_windows(units, size=15, overlap=5)
    assert len(windows) > 3
    assert all(w in " ".join(windows) for w in units)
    # consecutive windows share a sentence
    assert units[2] in windows[0] and units[2] in windows[1]


def test_rupee_amounts_are_not_split():
    parents, children = chunk_document("t.md", "## Travel\n\nHotel stays are capped at Rs. 6,000 per night in metro cities.")
    assert any("Rs. 6,000 per night" in c.text for c in children)


def test_promote_headings_for_pdf_style_text():
    text = "1. Leave Policy\n\n1.1 Sick Leave\nEmployees get 12 days.\n\nCONDUCT\nBe kind."
    out = promote_headings(text).splitlines()
    assert out[0] == "## 1. Leave Policy"
    assert out[2] == "### 1.1 Sick Leave"
    assert "## Conduct" in out
    assert "Employees get 12 days." in out


def test_docx_loading_keeps_headings_lists_and_tables(tmp_path):
    import docx

    d = docx.Document()
    d.add_heading("Acme Handbook", level=0)
    d.add_heading("Leave", level=1)
    d.add_heading("Sick Leave", level=2)
    d.add_paragraph("Employees get 12 days of paid sick leave.")
    d.add_paragraph("Certificate needed after 2 days.", style="List Bullet")
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Type", "Days"
    table.cell(1, 0).text, table.cell(1, 1).text = "Casual", "6"
    path = tmp_path / "policy.docx"
    d.save(path)

    (name, text), = load_documents(path)
    assert name == "policy.docx"
    assert "## Leave" in text and "### Sick Leave" in text
    assert "- Certificate needed after 2 days." in text
    assert "- Casual | 6" in text
    parents, _ = chunk_document(name, text)
    assert any(p.section == "Leave > Sick Leave" and "12 days" in p.text for p in parents)


def test_sample_docx_in_data_folder_loads():
    docs = dict(load_documents(DATA))
    if "hr_policy.docx" in docs:
        assert "Sick Leave" in docs["hr_policy.docx"]
