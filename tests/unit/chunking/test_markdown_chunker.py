from unittest.mock import MagicMock

import pytest

from context_retriever.rag.chunking._chunkers.markdown_chunker import MarkdownChunker
from context_retriever.rag.chunking.config import ChunkingConfig
from context_retriever.rag.chunking.augmented_metadata_generator import AugmentedMetadataGenerator
from context_retriever.rag.parsing.model import ParsedDocument


@pytest.fixture
def parsed_markdown_doc(sample_markdown) -> ParsedDocument:
    content = sample_markdown
    return ParsedDocument.from_raw_input(
        content=content,
        raw_toc=[],
        file_name="sample.md",
        format="markdown",
        page_count=1,
        pos2page_map={(0, len(content)): 1},
        pos2section_map={},
    )


@pytest.fixture
def chunker() -> MarkdownChunker:
    return MarkdownChunker(ChunkingConfig(chunk_size=300, chunk_overlap=50))


def test_multiple_headings_produce_multiple_chunks(parsed_markdown_doc, chunker):
    chunks = chunker.chunk_document(parsed_markdown_doc)
    assert len(chunks) >= 2


def test_no_chunk_significantly_exceeds_chunk_size(parsed_markdown_doc, chunker):
    chunks = chunker.chunk_document(parsed_markdown_doc)
    for chunk in chunks:
        # Allow 20% tolerance (langchain splitter is character-based, not token-based)
        assert len(chunk.text) <= chunker.config.chunk_size * 1.2, (
            f"Chunk text length {len(chunk.text)} exceeds {chunker.config.chunk_size * 1.2}"
        )


def test_each_chunk_section_heading_is_none_or_prefixed(parsed_markdown_doc, chunker):
    chunks = chunker.chunk_document(parsed_markdown_doc)
    for chunk in chunks:
        heading = chunk.metadata.section_heading
        assert heading is None or heading.startswith("#"), f"section_heading {heading!r} does not start with '#'"


def test_page_number_is_set_when_page_map_provided(parsed_markdown_doc, chunker):
    chunks = chunker.chunk_document(parsed_markdown_doc)
    # All chunks should be on page 1 because we supplied a single-page map
    for chunk in chunks:
        assert chunk.metadata.page_number == 1


def test_consecutive_chunks_share_text_when_overlap_nonzero():
    # Plain long text (no headings) forces character-level splitting with overlap
    long_text = "The quick brown fox jumps over the lazy dog. " * 30  # ~1350 chars
    doc = ParsedDocument.from_raw_input(
        content=long_text,
        raw_toc=[],
        file_name="sample.md",
        format="markdown",
        page_count=1,
        pos2page_map={(0, len(long_text)): 1},
        pos2section_map={},
    )
    chunker = MarkdownChunker(ChunkingConfig(chunk_size=300, chunk_overlap=80))
    chunks = chunker.chunk_document(doc)

    if len(chunks) < 2:
        pytest.skip("Not enough chunks — content is too short or chunk_size too large")

    overlap_found = False
    for i in range(len(chunks) - 1):
        tail = chunks[i].text[-80:]
        if any(tail[j : j + 20] in chunks[i + 1].text for j in range(0, max(1, len(tail) - 20), 5)):
            overlap_found = True
            break

    assert overlap_found, (
        "No overlap found between consecutive chunks even with chunk_overlap=80. "
        f"Chunk sizes: {[len(c.text) for c in chunks]}"
    )


def test_chunk_ids_follow_file_name_pattern(parsed_markdown_doc, chunker):
    chunks = chunker.chunk_document(parsed_markdown_doc)
    for idx, chunk in enumerate(chunks, start=1):
        assert chunk.id == f"sample_{idx}", f"Expected id 'sample_{idx}', got {chunk.id!r}"


# ---------------------------------------------------------------------------
# BaseDocumentChunker._validate_document_format
# ---------------------------------------------------------------------------


def _make_doc(format: str) -> ParsedDocument:
    content = "Sample content for this document. " * 5
    return ParsedDocument.from_raw_input(
        content=content,
        raw_toc=[],
        file_name="test.pdf",
        format=format,
        page_count=1,
        pos2page_map={(0, len(content)): 1},
        pos2section_map={},
    )


def test_validate_document_format_passes_for_markdown(chunker):
    chunker._validate_document_format(_make_doc("markdown"))  # must not raise


def test_validate_document_format_raises_for_non_markdown(chunker):
    with pytest.raises(ValueError, match="html"):
        chunker._validate_document_format(_make_doc("html"))


# ---------------------------------------------------------------------------
# MarkdownChunker — augmented metadata (content_generator integration)
# ---------------------------------------------------------------------------


def test_augmented_metadata_generator_is_not_initialized_before_use():
    chunker = MarkdownChunker(ChunkingConfig())
    assert chunker._augmented_metadata_generator is None


def test_augmented_metadata_generator_lazy_init_creates_chunking_generator(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    chunker = MarkdownChunker(ChunkingConfig())
    gen = chunker.augmented_metadata_generator
    assert isinstance(gen, AugmentedMetadataGenerator)
    assert chunker._augmented_metadata_generator is gen


def test_augmented_metadata_not_called_when_disabled(parsed_markdown_doc, chunker):
    mock_gen = MagicMock()
    chunker._augmented_metadata_generator = mock_gen
    chunker.chunk_document(parsed_markdown_doc, enable_augmented_metadata=False)
    mock_gen.write_chunk_summary.assert_not_called()
    mock_gen.infer_chunk_topics.assert_not_called()


def test_augmented_metadata_writes_summary_for_each_chunk(parsed_markdown_doc, chunker):
    mock_gen = MagicMock()
    mock_gen.write_chunk_summary.return_value = "A concise summary."
    mock_gen.infer_chunk_topics.return_value = None
    chunker._augmented_metadata_generator = mock_gen

    chunks = chunker.chunk_document(parsed_markdown_doc, enable_augmented_metadata=True)

    assert mock_gen.write_chunk_summary.call_count == len(chunks)
    assert all(c.metadata.summary == "A concise summary." for c in chunks)


def test_augmented_metadata_infers_topics_for_each_chunk(parsed_markdown_doc, chunker):
    mock_gen = MagicMock()
    mock_gen.write_chunk_summary.return_value = "Summary."
    mock_gen.infer_chunk_topics.return_value = ["topic1", "topic2"]
    chunker._augmented_metadata_generator = mock_gen

    chunks = chunker.chunk_document(parsed_markdown_doc, enable_augmented_metadata=True)

    assert mock_gen.infer_chunk_topics.call_count == len(chunks)
    assert all(c.metadata.topics == ["topic1", "topic2"] for c in chunks)
