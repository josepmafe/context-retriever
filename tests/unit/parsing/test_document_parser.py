from unittest.mock import MagicMock, patch

import pytest

from context_retriever.rag.parsing._parsers import get_parser
from context_retriever.rag.parsing.config import ParsingConfig
from context_retriever.rag.parsing.document_parser import DocumentParser
from context_retriever.rag.parsing._parsers.pdf_parser.deterministic_parser import DeterministicPDFParser
from context_retriever.rag.parsing._parsers.pdf_parser.llm_parser import LLMBasedPDFParser


@pytest.fixture
def mock_parsed_document():
    return MagicMock()


def test_parse_delegates_to_parser_from_factory(tmp_path, mock_parsed_document):
    # Create a real (non-empty) temp file so stat().st_size > 0
    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 fake content")

    mock_parser = MagicMock()
    mock_parser.parse.return_value = mock_parsed_document

    config = ParsingConfig()
    document_parser = DocumentParser(config=config)

    with patch("context_retriever.rag.parsing.document_parser.get_parser", return_value=mock_parser) as mock_factory:
        result = document_parser.parse(pdf_file)

    mock_factory.assert_called_once_with("pdf", config)
    mock_parser.parse.assert_called_once_with(pdf_file)
    assert result is mock_parsed_document


def test_parse_reuses_cached_parser_on_second_call(tmp_path, mock_parsed_document):
    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 fake content")

    mock_parser = MagicMock()
    mock_parser.parse.return_value = mock_parsed_document

    config = ParsingConfig()
    document_parser = DocumentParser(config=config)

    with patch("context_retriever.rag.parsing.document_parser.get_parser", return_value=mock_parser) as mock_factory:
        document_parser.parse(pdf_file)
        document_parser.parse(pdf_file)

    # factory should only be called once; second parse reuses the cached parser
    mock_factory.assert_called_once()
    assert mock_parser.parse.call_count == 2


def test_parse_passes_correct_config_to_factory(tmp_path, mock_parsed_document):
    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 fake content")

    mock_parser = MagicMock()
    mock_parser.parse.return_value = mock_parsed_document

    config = ParsingConfig(include_images=True)
    document_parser = DocumentParser(config=config)

    with patch("context_retriever.rag.parsing.document_parser.get_parser", return_value=mock_parser) as mock_factory:
        document_parser.parse(pdf_file)

    _, call_args = mock_factory.call_args
    # get_parser is called as get_parser(document_type, config)
    assert mock_factory.call_args[0][1] is config


def test_parse_empty_file_raises_value_error(tmp_path):
    empty_file = tmp_path / "empty.pdf"
    empty_file.write_bytes(b"")

    document_parser = DocumentParser(config=ParsingConfig())
    with pytest.raises(ValueError, match="empty"):
        document_parser.parse(empty_file)


def test_get_parser_returns_llm_parser_for_llm_type(tmp_path):
    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 fake content")

    config = ParsingConfig(parser_type="llm")
    document_parser = DocumentParser(config=config)
    parser = document_parser._get_parser(pdf_file)
    assert isinstance(parser, LLMBasedPDFParser)


def test_get_parser_returns_deterministic_parser_by_default(tmp_path):
    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 fake content")

    config = ParsingConfig()
    document_parser = DocumentParser(config=config)
    parser = document_parser._get_parser(pdf_file)
    assert isinstance(parser, DeterministicPDFParser)


def test_get_parser_raises_for_unsupported_document_type():
    with pytest.raises(ValueError, match="docx"):
        get_parser("docx", ParsingConfig())
