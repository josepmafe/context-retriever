import pytest

from context_retriever.rag.parsing._parsers.pdf_parser.llm_parser import LLMBasedPDFParser
from context_retriever.rag.parsing.config import ParsingConfig


@pytest.fixture
def parser() -> LLMBasedPDFParser:
    return LLMBasedPDFParser(ParsingConfig())


def test_llm_parser_parse_raises_not_implemented(tmp_path, parser):
    """LLMBasedPDFParser.parse() is a stub that always raises NotImplementedError."""
    dummy_pdf = tmp_path / "doc.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4 stub")
    with pytest.raises(NotImplementedError):
        parser.parse(dummy_pdf)
