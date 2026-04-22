from typing import TYPE_CHECKING

from ._vector_stores import get_vector_store
from .._shared.observability import log_time

if TYPE_CHECKING:
    from .config import VectorSearchConfig
    from .model import RetrievedDocuments
    from ._vector_stores.base_vector_store import BaseVectorStore
    from ..chunking.model import ChunkedDocument


class VectorStore:
    """High-level façade over the underlying vector store implementation.

    Delegates to the backend returned by
    :func:`~context_retriever.rag.vector_search._vector_stores.get_vector_store`
    and applies timing instrumentation around :meth:`add` and :meth:`search`.
    """

    def __init__(self, config: "VectorSearchConfig"):
        self.config = config
        self._vector_store: "BaseVectorStore | None" = None

    @log_time(msg="Added documents")
    def add(self, chunked_document: "ChunkedDocument"):
        """Add the given chunked document to the vector store."""
        vector_store = self._get_vector_store()
        vector_store.add(chunked_document)

    @log_time(msg="Retrieved documents")
    def search(
        self,
        query: str,
        *,
        enable_multi_query: bool = False,
        enable_reranking: bool = False,
        **kwargs,
    ) -> "RetrievedDocuments":
        """Search the vector store for the given query and return a list of documents."""
        vector_store = self._get_vector_store()
        return vector_store.search(
            query,
            enable_multi_query=enable_multi_query,
            enable_reranking=enable_reranking,
            **kwargs,
        )

    def _get_vector_store(self) -> "BaseVectorStore":
        """Return the backend vector-store instance, creating it on the first call."""
        if self._vector_store is None:
            self._vector_store = get_vector_store(self.config)
        return self._vector_store
