from unittest.mock import MagicMock, patch

import pytest

from context_retriever.rag.chunking._chunkers import get_chunker
from context_retriever.rag.chunking._chunkers.markdown_chunker import MarkdownChunker
from context_retriever.rag.chunking.config import ChunkingConfig
from context_retriever.rag.chunking.document_chunker import DocumentChunker
from context_retriever.rag.parsing.model import ParsedDocument


def make_parsed_doc(content: str = "Some content " * 30) -> ParsedDocument:
    return ParsedDocument.from_raw_input(
        content=content,
        raw_toc=[],
        file_name="test.pdf",
        format="markdown",
        page_count=1,
        pos2page_map={(0, len(content)): 1},
        pos2section_map={},
    )


def test_chunk_document_delegates_to_chunker_from_factory():
    mock_chunker = MagicMock()
    mock_chunker.chunk_document.return_value = [MagicMock()]

    config = ChunkingConfig()
    doc = make_parsed_doc()

    with patch("context_retriever.rag.chunking.document_chunker.get_chunker", return_value=mock_chunker):
        result = DocumentChunker(config=config).chunk_document(doc)

    mock_chunker.chunk_document.assert_called_once_with(doc)
    assert result == mock_chunker.chunk_document.return_value


def test_chunk_document_factory_receives_correct_config():
    mock_chunker = MagicMock()
    mock_chunker.chunk_document.return_value = []

    config = ChunkingConfig(chunk_size=500, chunk_overlap=100)
    doc = make_parsed_doc()

    with patch(
        "context_retriever.rag.chunking.document_chunker.get_chunker", return_value=mock_chunker
    ) as mock_factory:
        DocumentChunker(config=config).chunk_document(doc)

    mock_factory.assert_called_once_with(config)


def test_chunk_document_empty_content_raises_value_error():
    config = ChunkingConfig()
    # ParsedDocument.from_raw_input accepts empty content; DocumentChunker rejects it
    doc = ParsedDocument.from_raw_input(
        content="",
        raw_toc=[],
        file_name="test.pdf",
        format="markdown",
        page_count=0,
        pos2page_map={},
        pos2section_map={},
    )
    with pytest.raises(ValueError):
        DocumentChunker(config=config).chunk_document(doc)


def test_chunker_is_cached_after_first_call():
    mock_chunker = MagicMock()
    mock_chunker.chunk_document.return_value = []

    config = ChunkingConfig()
    chunker_obj = DocumentChunker(config=config)
    doc = make_parsed_doc()

    with patch(
        "context_retriever.rag.chunking.document_chunker.get_chunker", return_value=mock_chunker
    ) as mock_factory:
        chunker_obj.chunk_document(doc)
        chunker_obj.chunk_document(doc)

    mock_factory.assert_called_once()


# ---------------------------------------------------------------------------
# get_chunker factory
# ---------------------------------------------------------------------------


def test_get_chunker_returns_markdown_chunker_for_default_config():
    chunker = get_chunker(ChunkingConfig())
    assert isinstance(chunker, MarkdownChunker)


def test_get_chunker_raises_for_unsupported_type():
    mock_config = MagicMock()
    mock_config.chunker_type = "xml"
    with pytest.raises(ValueError, match="xml"):
        get_chunker(mock_config)
