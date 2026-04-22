"""High-level pipeline functions for adding documents to and retrieving them from the vector store."""

from typing import TYPE_CHECKING

from context_retriever.rag import RAGConfig, DocumentChunker, DocumentParser, VectorStore

if TYPE_CHECKING:
    from context_retriever.rag.vector_search.model import RetrievedDocuments


def add_to_vector_store(file_path, *, config: "RAGConfig | None" = None):
    """Parse, chunk, and index *file_path* into the vector store.

    Args:
        file_path: Path to the document to ingest.
        config: RAG configuration.  Defaults to ``RAGConfig()`` when omitted.
    """
    if config is None:
        config = RAGConfig()

    parsed_document = DocumentParser(config=config.parsing).parse(file_path)
    chunked_document = DocumentChunker(config=config.chunking).chunk_document(parsed_document)
    VectorStore(config=config.vector_search).add(chunked_document)


def retrieve_from_vector_store(query: str, *, config: "RAGConfig | None" = None, **kwargs) -> "RetrievedDocuments":
    """Search the vector store for chunks relevant to *query*.

    Args:
        query: The search query.
        config: RAG configuration.  Defaults to ``RAGConfig()`` when omitted.
        **kwargs: Additional keyword arguments forwarded to
            :meth:`VectorStore.search` (e.g. ``where``, ``enable_multi_query``,
            ``enable_reranking``).

    Returns:
        A list of :class:`~context_retriever.rag.vector_search.model.Document`
        instances ordered by relevance.
    """
    if config is None:
        config = RAGConfig()

    return VectorStore(config=config.vector_search).search(query, **kwargs)
