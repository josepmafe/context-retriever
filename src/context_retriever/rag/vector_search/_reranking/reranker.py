from typing import TYPE_CHECKING

from ._rerankers import get_reranker
from ..config import VectorSearchConfig
from ..._shared.observability import log_time

if TYPE_CHECKING:
    from ._rerankers import BaseReRanker
    from ..model import RetrievedDocuments


class ReRanker:
    """High-level re-ranker that delegates to the backend selected by the config.

    The underlying :class:`~context_retriever.rag.vector_search._reranking._rerankers.base_reranker.BaseReRanker`
    is created lazily on the first :meth:`rerank` call.
    """

    def __init__(self, config: "VectorSearchConfig"):
        self.config = config
        self._reranker: "BaseReRanker | None" = None

    @log_time(msg="Re-ranked retrieved documents")
    def rerank(self, query: str, docs: "RetrievedDocuments") -> "RetrievedDocuments":
        reranker = self._get_reranker()
        return reranker.rerank(query, docs)

    def _get_reranker(self) -> "BaseReRanker":
        """Return the backend reranker instance, creating it on the first call."""
        if self._reranker is None:
            self._reranker = get_reranker(self.config)
        return self._reranker
