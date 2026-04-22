from context_retriever.rag.vector_search.model import Document, DocumentMetadata, RetrievedDocuments


def make_metadata(**kwargs) -> DocumentMetadata:
    defaults = dict(file_name="test.pdf", file_type="pdf", char_count=100)
    defaults.update(kwargs)
    return DocumentMetadata(**defaults)


def test_document_construction():
    meta = make_metadata()
    doc = Document(id="doc_1", text="hello world", metadata=meta)
    assert doc.id == "doc_1"
    assert doc.text == "hello world"


def test_document_metadata_optional_fields_default_to_none():
    meta = make_metadata()
    assert meta.page_number is None
    assert meta.section_level is None
    assert meta.section_heading is None


def test_document_metadata_page_numbers_defaults_to_empty_string():
    meta = make_metadata()
    assert meta.page_numbers == ""


def test_document_metadata_section_headings_defaults_to_empty_string():
    meta = make_metadata()
    assert meta.section_headings == ""


def test_document_metadata_extra_fields_are_ignored():
    # extra="ignore" — unknown fields are silently dropped
    meta = DocumentMetadata(
        file_name="f.pdf",
        file_type="pdf",
        char_count=10,
        unknown_field="should be ignored",
    )
    assert not hasattr(meta, "unknown_field")


def test_document_from_raw_input():
    doc = Document.from_raw_input(
        id="chunk_42",
        text="some text here",
        metadata={"file_name": "f.pdf", "file_type": "pdf", "char_count": 14},
    )
    assert doc.text == "some text here"
    assert doc.metadata.file_name == "f.pdf"


def test_retrieved_documents_is_list_of_documents():
    meta = make_metadata()
    docs: RetrievedDocuments = [Document(id=f"doc_{i}", text=f"text {i}", metadata=meta) for i in range(3)]
    assert len(docs) == 3
    assert all(isinstance(d, Document) for d in docs)


def test_document_hash_is_consistent():
    meta = make_metadata()
    doc1 = Document(id="doc_1", text="hello", metadata=meta)
    doc2 = Document(id="doc_1", text="hello", metadata=meta)
    assert hash(doc1) == hash(doc2)
