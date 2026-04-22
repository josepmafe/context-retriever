import pytest
from pydantic import ValidationError

from context_retriever.rag.chunking.model import Chunk, ChunkMetadata, ChunkedDocument


def make_metadata(**kwargs) -> ChunkMetadata:
    defaults = dict(
        index=0,
        n_chunks=1,
        start_pos=0,
        end_pos=100,
        file_name="sample.pdf",
        format="markdown",
    )
    defaults.update(kwargs)
    return ChunkMetadata(**defaults)


def test_chunk_metadata_char_count():
    meta = make_metadata(start_pos=10, end_pos=60)
    assert meta.char_count == 50


def test_chunk_metadata_file_type_from_extension():
    meta = make_metadata(file_name="report.pdf")
    assert meta.file_type == "pdf"


def test_chunk_metadata_file_type_docx():
    meta = make_metadata(file_name="document.docx")
    assert meta.file_type == "docx"


def test_chunk_metadata_page_number_returns_first_page():
    meta = make_metadata(page_numbers=[2, 3, 4])
    assert meta.page_number == 2


def test_chunk_metadata_page_number_is_none_when_no_pages():
    meta = make_metadata(page_numbers=None)
    assert meta.page_number is None


def test_chunk_metadata_section_heading_lowest_level():
    meta = make_metadata(section_headings=[(1, "Introduction"), (2, "Background")])
    # lowest level = highest number = 2
    assert meta.section_heading == "## Background"


def test_chunk_metadata_section_heading_none_when_no_sections():
    meta = make_metadata(section_headings=None)
    assert meta.section_heading is None


def test_chunk_metadata_invalid_index_raises():
    with pytest.raises(ValidationError):
        ChunkMetadata(
            index=5,
            n_chunks=3,  # index >= n_chunks
            start_pos=0,
            end_pos=100,
            file_name="test.pdf",
            format="markdown",
        )


def test_chunk_metadata_invalid_positions_raises():
    with pytest.raises(ValidationError):
        ChunkMetadata(
            index=0,
            n_chunks=1,
            start_pos=100,
            end_pos=50,  # start >= end
            file_name="test.pdf",
            format="markdown",
        )


def test_chunk_from_raw_input_id_pattern():
    meta = make_metadata(file_name="my report.pdf")
    chunk = Chunk.from_raw_input(idx=3, raw_chunk="A" * 60, chunk_metadata=meta)
    assert chunk.id == "my_report_3"


def test_chunk_id_validates_against_file_name():
    meta = make_metadata(file_name="sample.pdf")
    chunk = Chunk(id="sample_0", text="B" * 60, metadata=meta)
    assert chunk.id == "sample_0"


def test_chunk_id_invalid_raises():
    meta = make_metadata(file_name="sample.pdf")
    with pytest.raises(ValidationError):
        Chunk(id="wrong_id_format", text="C" * 60, metadata=meta)


def test_chunked_document_is_list_of_chunks():
    meta = make_metadata()
    chunk = Chunk.from_raw_input(idx=0, raw_chunk="D" * 60, chunk_metadata=meta)
    chunked: ChunkedDocument = [chunk]
    assert len(chunked) == 1
    assert isinstance(chunked[0], Chunk)


def test_chunk_hash_is_deterministic():
    meta = make_metadata()
    text = "E" * 60
    chunk = Chunk.from_raw_input(idx=0, raw_chunk=text, chunk_metadata=meta)
    assert chunk.hash == chunk.hash  # same object
    chunk2 = Chunk.from_raw_input(idx=0, raw_chunk=text, chunk_metadata=meta)
    assert chunk.hash == chunk2.hash
