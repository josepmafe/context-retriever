import abc
import logging
from typing import TYPE_CHECKING

from ..multi_query_generator import MultiQueryGenerator
from .._reranking import ReRanker
from ..._shared.retrier import retry

if TYPE_CHECKING:
    from ..config import VectorSearchConfig
    from ..model import RetrievedDocuments
    from ...chunking.model import ChunkedDocument


logger = logging.getLogger(__name__)


class BaseVectorStore(abc.ABC):
    """Abstract base class for vector-store backends.

    Provides lazy-initialised accessors for the
    :class:`~context_retriever.rag.vector_search.content_generator.VectorSearchContentGenerator`
    (used for multi-query expansion) and the
    :class:`~context_retriever.rag.vector_search._reranking.ReRanker` (used for
    re-ranking), as well as shared helper methods that concrete implementations
    can call.
    """

    def __init__(self, config: "VectorSearchConfig"):
        self.config = config
        self._multi_query_generator: "MultiQueryGenerator | None" = None  # lazy initialization
        self._reranker: "ReRanker | None" = None  # lazy initialization

    @property
    def multi_query_generator(self) -> "MultiQueryGenerator":
        """The multi-query content generator, initialised lazily on first access."""
        if self._multi_query_generator is None:
            self._multi_query_generator = MultiQueryGenerator(
                model_name=self.config.multi_query.model_name,
                model_provider=self.config.multi_query.model_provider,
                api_key=self.config.multi_query.provider_api_key,
                max_retries=self.config.multi_query.max_retries,
            )
        return self._multi_query_generator

    @property
    def reranker(self) -> "ReRanker":
        """The re-ranker, initialised lazily on first access."""
        if self._reranker is None:
            self._reranker = ReRanker(self.config)
        return self._reranker

    @abc.abstractmethod
    def add(self, chunked_document: "ChunkedDocument"):
        """Add the given chunked document chunks to the vector store."""
        ...

    @abc.abstractmethod
    def search(self, query: str) -> "RetrievedDocuments":
        """Search the vector store for the given query and return a list of retrieved documents."""
        ...

    @retry(
        max_attempts=lambda self, *_, **__: self.config.multi_query.max_retries,
        catch=(ValueError,),
    )
    def _generate_alternative_queries(self, query: str) -> list[str]:
        """Generate semantically equivalent alternative queries for multi-query retrieval.

        Raises:
            ValueError: When the LLM does not return the expected number of queries.
                The :func:`~context_retriever.rag._shared.retrier.retry` decorator will
                retry up to ``config.multi_query.max_retries`` times before propagating
                the error.
        """
        alternative_queries = self.multi_query_generator.generate_alternative_queries(
            query, n_queries=self.config.multi_query.n_alternative_queries
        )

        n_alternative_queries = len(alternative_queries)
        if n_alternative_queries != self.config.multi_query.n_alternative_queries:
            raise ValueError(
                f"Expected {self.config.multi_query.n_alternative_queries} alternative queries "
                f"but got {n_alternative_queries}."
            )

        logger.info("Generated %d alternative queries", n_alternative_queries)
        return alternative_queries

    def _rerank_retrieved_docs(self, query: str, retrieved_docs: "RetrievedDocuments") -> "RetrievedDocuments":
        """Re-rank `retrieved_docs` by relevance to `query` using the configured reranker."""
        return self.reranker.rerank(query, retrieved_docs)
