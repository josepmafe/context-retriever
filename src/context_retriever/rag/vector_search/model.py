from typing import Self, TypeAlias

from pydantic import BaseModel, ConfigDict


class DocumentMetadata(BaseModel):
    """Metadata attached to a document retrieved from the vector store.

    Mirrors the fields stored by
    :meth:`~context_retriever.rag.vector_search._vector_stores.chromadb_vector_store.ChromaDBVectorStore._format_chunk_metadata`.
    Extra fields returned by the vector store are silently ignored.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    file_name: str
    file_type: str
    page_number: int | None = None
    page_numbers: str = ""
    char_count: int
    section_level: int | None = None
    section_heading: str | None = None
    section_headings: str = ""


class Document(BaseModel):
    """A document retrieved from the vector store."""

    id: str
    text: str
    metadata: DocumentMetadata

    @classmethod
    def from_raw_input(cls, id: str, text: str, metadata: dict) -> Self:
        """Construct a :class:`Document` from raw vector-store query results."""
        chunk_metadata = DocumentMetadata(**metadata)
        return cls(id=id, text=text, metadata=chunk_metadata)

    def __hash__(self):
        # the chunk id is unique
        return self.id.__hash__()


RetrievedDocuments: TypeAlias = list[Document]
