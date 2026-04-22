"""
Tests for DeterministicPDFParser.

Includes:
- Migrated regression tests for bugs I-3 and I-8
- New behavioural unit tests
- Real parse() smoke test against tests/fixtures/sample.pdf
- No-TOC path tests (lines 36, 123-143, 146-159) using tests/fixtures/sample_no_toc.pdf
"""

import pytest

from context_retriever.rag.parsing._parsers.pdf_parser.deterministic_parser import DeterministicPDFParser
from context_retriever.rag.parsing.config import ParsingConfig


@pytest.fixture
def parser() -> DeterministicPDFParser:
    return DeterministicPDFParser(ParsingConfig())


# ---------------------------------------------------------------------------
# Migrated — I-3: repeated heading title in _get_pos_to_section_map
# ---------------------------------------------------------------------------


def test_section_map_repeated_heading_maps_to_correct_position(parser):
    """
    When the same heading title appears more than once, each TOC entry must resolve
    to its own occurrence in the document, not always to the first.
    """
    md_content = (
        "# Introduction\n"
        "First section content.\n\n"
        "## Background\n"
        "Background content.\n\n"
        "# Introduction\n"
        "Second introduction content.\n\n"
        "## Results\n"
        "Results content."
    )

    document_toc = [
        (1, "Introduction", 1),
        (2, "Background", 1),
        (1, "Introduction", 3),
        (2, "Results", 3),
    ]

    first_intro_pos = md_content.find("# Introduction")
    second_intro_pos = md_content.find("# Introduction", first_intro_pos + 1)

    pos2section_map = parser._get_pos_to_section_map(document_toc, md_content)
    section_starts = [start for (start, _end) in pos2section_map]

    assert second_intro_pos in section_starts, (
        f"Second 'Introduction' heading is at position {second_intro_pos}, "
        f"but it is not present as a section start in the map. "
        f"Actual section starts: {sorted(section_starts)}\n"
        f"Bug: both entries resolve to the first occurrence at position {first_intro_pos}."
    )


def test_section_map_repeated_heading_second_entry_has_correct_start(parser):
    """
    The second TOC entry for 'Introduction' must start at the second occurrence.
    """
    md_content = "# Introduction\nFirst section content.\n\n# Introduction\nSecond introduction content."

    document_toc = [
        (1, "Introduction", 1),
        (1, "Introduction", 2),
    ]

    first_pos = md_content.find("# Introduction")
    second_pos = md_content.find("# Introduction", first_pos + 1)

    pos2section_map = parser._get_pos_to_section_map(document_toc, md_content)
    intro_ranges = sorted((s, e) for (s, e), (lvl, title) in pos2section_map.items() if title == "Introduction")

    assert len(intro_ranges) == 2, f"Expected 2 ranges for the two 'Introduction' entries, got {intro_ranges}"
    second_range_start = intro_ranges[1][0]
    assert second_range_start == second_pos, (
        f"Second 'Introduction' range starts at {second_range_start}, expected {second_pos}."
    )


# ---------------------------------------------------------------------------
# Migrated — I-8: missing '\n' separator in _get_pos_to_page_map
# ---------------------------------------------------------------------------


def test_page_map_last_char_of_last_page_is_attributed(parser):
    """
    _parse_with_toc joins pages with '\n'; _get_pos_to_page_map must account for
    that separator so the last character of the joined string is attributed to a page.
    """
    page1 = "First page content"  # len 18
    page2 = "Second page content"  # len 19
    pages = [page1, page2]

    joined = "\n".join(pages)
    last_char_pos = len(joined) - 1

    pos2page_map = parser._get_pos_to_page_map(pages, page_separator="\n")

    page_for_last_char = next(
        (p for (s, e), p in pos2page_map.items() if s <= last_char_pos < e),
        None,
    )

    assert page_for_last_char == 2, (
        f"Last character at position {last_char_pos} (joined len={len(joined)}) "
        f"should be on page 2, but got: {page_for_last_char}."
    )


def test_page_map_covers_all_page_content_positions(parser):
    """
    Every character position that is actual page content must fall in exactly one
    page range (separator positions are intentionally excluded).
    """
    sep = "\n"
    pages = ["alpha", "beta", "gamma"]
    joined = sep.join(pages)

    pos2page_map = parser._get_pos_to_page_map(pages, page_separator=sep)

    separator_positions: set[int] = set()
    offset = 0
    for page in pages[:-1]:
        offset += len(page)
        separator_positions.add(offset)
        offset += len(sep)

    uncovered_content = [
        pos
        for pos in range(len(joined))
        if pos not in separator_positions and not any(s <= pos < e for (s, e) in pos2page_map)
    ]

    assert uncovered_content == [], (
        f"Content positions {uncovered_content} in the joined string (len={len(joined)}) "
        f"are not covered by any page range.\n"
        f"pos2page_map: {pos2page_map}"
    )


# ---------------------------------------------------------------------------
# New unit tests
# ---------------------------------------------------------------------------


def test_single_page_document_produces_one_entry_page_map(parser):
    pages = ["This is the only page of the document."]
    pos2page_map = parser._get_pos_to_page_map(pages)
    assert len(pos2page_map) == 1
    assert list(pos2page_map.values()) == [1]


def test_document_with_no_headings_produces_empty_section_map(parser):
    pos2section_map = parser._get_pos_to_section_map([], "some document content with no headings")
    assert pos2section_map == {}


def test_parse_returns_parsed_document_with_non_empty_content(sample_pdf_path, parser):
    """Smoke test: parse a real PDF and check content is non-empty."""
    result = parser.parse(sample_pdf_path)
    assert result.content
    assert result.metadata.page_count >= 1
    assert result.metadata.file_name == sample_pdf_path.name


# ---------------------------------------------------------------------------
# No-TOC path — line 36, _parse_without_toc (123-143), _generate_synthetic_toc (146-159)
# ---------------------------------------------------------------------------


def test_parse_no_toc_takes_without_toc_branch(sample_no_toc_pdf_path, parser):
    """Line 36: when pymupdf finds no TOC the without-toc branch is taken.
    The returned document must still have content and the correct page count."""
    import pymupdf

    doc = pymupdf.open(sample_no_toc_pdf_path)
    assert doc.get_toc() == [], "Fixture must have no TOC for this test to be meaningful"

    result = parser.parse(sample_no_toc_pdf_path)
    assert result.content
    assert result.metadata.page_count == doc.page_count


def test_parse_without_toc_strips_end_of_page_markers(sample_no_toc_pdf_path, parser):
    """Lines 136-138: '--- end of page N ---' markers must be absent from the final content."""
    import re

    result = parser.parse(sample_no_toc_pdf_path)
    assert not re.search(r"--- end of page", result.content), "End-of-page markers were not stripped from content"


def test_parse_without_toc_cleans_bold_headers(sample_no_toc_pdf_path, parser):
    """Line 132: '## **Heading**' patterns must be rewritten to '## Heading'."""
    import re

    result = parser.parse(sample_no_toc_pdf_path)
    assert not re.search(r"#+\s\*\*.*?\*\*", result.content), "Bold-wrapped headers were not cleaned up"


def test_parse_without_toc_page_map_has_one_entry_per_page(sample_no_toc_pdf_path, parser):
    """Lines 140-141: pos2page_map must have exactly one entry per non-empty page."""
    import pymupdf

    doc = pymupdf.open(sample_no_toc_pdf_path)
    _, _, pos2page_map, _ = parser._parse_without_toc(doc)
    assert len(pos2page_map) == doc.page_count


def test_parse_without_toc_returns_synthetic_toc_list(sample_no_toc_pdf_path, parser):
    """Lines 142, 143: synthetic_toc must be a list (possibly empty)."""
    import pymupdf

    doc = pymupdf.open(sample_no_toc_pdf_path)
    _, synthetic_toc, _, _ = parser._parse_without_toc(doc)
    assert isinstance(synthetic_toc, list)


def test_generate_synthetic_toc_assigns_correct_page_numbers(parser):
    """Lines 150-154: each heading is mapped to the first page whose content contains it."""
    md_content = "## Introduction\nsome text\n## Results\nmore text"
    pages_content = ["Introduction some text", "Results more text"]

    toc = parser._generate_synthetic_toc(md_content, pages_content)

    assert len(toc) == 2
    assert toc[0] == [2, "Introduction", 1]
    assert toc[1] == [2, "Results", 2]


def test_generate_synthetic_toc_heading_level_from_prefix(parser):
    """Lines 148-149: heading level equals the number of '#' characters."""
    md_content = "# Top\n## Sub\n### SubSub\n"
    pages_content = ["Top Sub SubSub"]

    toc = parser._generate_synthetic_toc(md_content, pages_content)

    levels = [entry[0] for entry in toc]
    assert levels == [1, 2, 3]


def test_generate_synthetic_toc_heading_not_in_any_page_gets_minus_one(parser):
    """Lines 155-158: a heading absent from all pages receives page_number=-1."""
    md_content = "## Ghost Section\nsome content"
    pages_content = ["completely unrelated page content here"]

    toc = parser._generate_synthetic_toc(md_content, pages_content)

    assert len(toc) == 1
    assert toc[0][2] == -1, f"Expected page_number=-1 for missing heading, got {toc[0][2]}"


def test_generate_synthetic_toc_no_headings_returns_empty(parser):
    """Lines 146-147: document with no '#' headings produces an empty TOC."""
    md_content = "plain text with no headings at all"
    pages_content = ["plain text with no headings at all"]

    toc = parser._generate_synthetic_toc(md_content, pages_content)

    assert toc == []
