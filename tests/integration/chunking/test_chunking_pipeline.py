import pytest

from context_retriever.rag.chunking._chunkers.markdown_chunker import MarkdownChunker
from context_retriever.rag.chunking.config import ChunkingConfig
from context_retriever.rag.parsing._parsers.pdf_parser.deterministic_parser import DeterministicPDFParser
from context_retriever.rag.parsing.config import ParsingConfig

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def parsed_sample(sample_pdf_path):
    parser = DeterministicPDFParser(ParsingConfig())
    return parser.parse(sample_pdf_path)


@pytest.fixture(scope="module")
def chunks(parsed_sample):
    chunker = MarkdownChunker(ChunkingConfig())
    return chunker.chunk_document(parsed_sample)


def test_chunking_produces_at_least_one_chunk(chunks):
    assert len(chunks) >= 1


def test_all_chunks_have_non_empty_text(chunks):
    for chunk in chunks:
        assert chunk.text, f"Chunk {chunk.id} has empty text"


def test_all_chunks_page_number_is_none_or_positive(chunks):
    for chunk in chunks:
        page_num = chunk.metadata.page_number
        assert page_num is None or page_num >= 1, f"Chunk {chunk.id} has invalid page_number: {page_num}"


def test_all_chunk_ids_are_unique(chunks):
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)), "Duplicate chunk ids found"


def test_augmented_metadata_skipped_without_api_key(parsed_sample):
    chunker = MarkdownChunker(ChunkingConfig(enable_augmented_metadata=False))
    chunks = chunker.chunk_document(parsed_sample)
    for chunk in chunks:
        assert chunk.metadata.summary is None
        assert chunk.metadata.topics is None
