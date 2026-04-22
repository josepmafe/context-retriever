import pytest

from context_retriever.rag.parsing._parsers.pdf_parser.deterministic_parser import DeterministicPDFParser
from context_retriever.rag.parsing._parsers.pdf_parser.llm_parser import LLMBasedPDFParser
from context_retriever.rag.parsing.config import ParsingConfig

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# DeterministicPDFParser — no API key required
# ---------------------------------------------------------------------------


@pytest.fixture
def deterministic_parser() -> DeterministicPDFParser:
    return DeterministicPDFParser(ParsingConfig())


def test_deterministic_parse_returns_non_empty_content(sample_pdf_path, deterministic_parser):
    result = deterministic_parser.parse(sample_pdf_path)
    assert result.content, "Parsed content should not be empty"


def test_deterministic_parse_page_count_is_positive(sample_pdf_path, deterministic_parser):
    result = deterministic_parser.parse(sample_pdf_path)
    assert result.metadata.page_count >= 1


def test_deterministic_parse_toc_entries_have_titles(sample_pdf_path, deterministic_parser):
    result = deterministic_parser.parse(sample_pdf_path)
    for entry in result.toc.entries:
        assert entry.title, f"TOC entry has an empty title: {entry}"


def test_deterministic_parse_file_name_matches(sample_pdf_path, deterministic_parser):
    result = deterministic_parser.parse(sample_pdf_path)
    assert result.metadata.file_name == sample_pdf_path.name


# ---------------------------------------------------------------------------
# LLMBasedPDFParser — stub raises NotImplementedError (no key required)
# ---------------------------------------------------------------------------


def test_llm_parser_raises_not_implemented(sample_pdf_path):
    parser = LLMBasedPDFParser(ParsingConfig(parser_type="llm"))
    with pytest.raises(NotImplementedError):
        parser.parse(sample_pdf_path)
