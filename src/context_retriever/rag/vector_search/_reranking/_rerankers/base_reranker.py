import abc
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...model import RetrievedDocuments


class BaseReRanker(abc.ABC):
    """Abstract base class for re-ranker backends."""

    @abc.abstractmethod
    def rerank(self, query: str, docs: "RetrievedDocuments") -> "RetrievedDocuments":
        """Re-order *docs* by descending relevance to *query* and return them."""
        ...
