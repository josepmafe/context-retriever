from context_retriever.rag.parsing.model import (
    DocumentMetadata,
    DocumentTableOfContents,
    ParsedDocument,
    TableOfContentsEntry,
)


def test_parsed_document_from_raw_input():
    doc = ParsedDocument.from_raw_input(
        content="# Hello\nSome content here.",
        raw_toc=[(1, "Hello", 1)],
        file_name="sample.pdf",
        format="markdown",
        page_count=1,
        pos2page_map={(0, 26): 1},
        pos2section_map={(0, 26): (1, "Hello")},
    )
    assert doc.content == "# Hello\nSome content here."
    assert doc.metadata.file_name == "sample.pdf"
    assert doc.metadata.page_count == 1
    assert len(doc.toc.entries) == 1


def test_document_metadata_with_empty_maps():
    meta = DocumentMetadata(
        file_name="test.pdf",
        format="markdown",
        page_count=2,
        pos_to_page_map={},
        pos_to_section_map={},
    )
    assert meta.pos_to_page_map == {}
    assert meta.pos_to_section_map == {}


def test_table_of_contents_entry_serialization():
    entry = TableOfContentsEntry(page_number=3, level=2, title="Background")
    d = entry.model_dump()
    assert d["page_number"] == 3
    assert d["level"] == 2
    assert d["title"] == "Background"


def test_document_toc_from_raw_input():
    raw = [(1, "Introduction", 1), (2, "Methods", 2), (1, "Conclusion", 5)]
    toc = DocumentTableOfContents.from_raw_input(raw)
    assert len(toc.entries) == 3
    assert toc.entries[0].title == "Introduction"
    assert toc.entries[1].level == 2
    assert toc.entries[2].page_number == 5


def test_document_toc_from_empty_raw_input():
    toc = DocumentTableOfContents.from_raw_input([])
    assert toc.entries == []


def test_parsed_document_get_pages_by_position():
    doc = ParsedDocument.from_raw_input(
        content="page1content" + "page2content",
        raw_toc=[],
        file_name="test.pdf",
        format="markdown",
        page_count=2,
        pos2page_map={(0, 12): 1, (12, 24): 2},
        pos2section_map={},
    )
    assert doc.get_pages_by_position(5) == [1]
    assert doc.get_pages_by_position(15) == [2]


def test_parsed_document_get_sections_by_position():
    doc = ParsedDocument.from_raw_input(
        content="introductionresults",
        raw_toc=[],
        file_name="test.pdf",
        format="markdown",
        page_count=1,
        pos2page_map={(0, 19): 1},
        pos2section_map={(0, 12): (1, "Introduction"), (12, 19): (1, "Results")},
    )
    sections = doc.get_sections_by_position(5)
    assert (1, "Introduction") in sections
