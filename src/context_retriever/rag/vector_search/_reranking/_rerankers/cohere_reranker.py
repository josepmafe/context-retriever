from typing import TYPE_CHECKING

import cohere

from .base_reranker import BaseReRanker
from ...._shared.observability import log_usage

if TYPE_CHECKING:
    from cohere import V2RerankResponse

    from ...config import VectorSearchConfig
    from ...model import RetrievedDocuments


class CohereReRanker(BaseReRanker):
    """Cross-encoder re-ranker backed by the Cohere Rerank API.

    Calls ``cohere.ClientV2.rerank`` with the configured model and sorts
    the input documents according to the returned relevance scores.
    """

    def __init__(self, config: "VectorSearchConfig"):
        self.config = config
        self.client = cohere.ClientV2(api_key=self.config.reranking.provider_api_key.get_secret_value())
        self._validate_model()

    def rerank(self, query: str, docs: "RetrievedDocuments") -> "RetrievedDocuments":
        """Re-rank *docs* by relevance to *query* using the Cohere Rerank API."""
        response = self._rerank(query, docs)
        id_to_ranking_map = {chunk.id: result.index for chunk, result in zip(docs, response.results)}
        return sorted(docs, key=lambda doc: id_to_ranking_map.get(doc.id, len(docs)))

    @log_usage
    def _rerank(self, query: str, docs: "RetrievedDocuments") -> "V2RerankResponse":
        return self.client.rerank(
            model=self.config.reranking.model_name,
            query=query,
            documents=[doc.text for doc in docs],
            # max_retries is total attempts; Cohere SDK expects number of retries (attempts - 1).
            request_options={"max_retries": max(0, self.config.reranking.max_retries - 1)},
        )

    def _validate_model(self):
        """Verify the configured model exists in the Cohere API.

        Raises:
            ValueError: If the model name is not recognised by Cohere.
        """
        try:
            self.client.models.get(model=self.config.reranking.model_name)
        except cohere.NotFoundError as nfe:
            raise ValueError(nfe.body["message"])
