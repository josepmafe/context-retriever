from typing import TYPE_CHECKING, get_args

if TYPE_CHECKING:
    from .base_reranker import BaseReRanker
    from ...config import VectorSearchConfig


def get_reranker(config: "VectorSearchConfig") -> "BaseReRanker":
    """Return the reranker backend for the given *config*.

    Raises:
        ValueError: If ``config.reranking.reranker_type`` is not a recognised type.
    """
    if config.reranking.reranker_type == "cross-encoder":
        from .cohere_reranker import CohereReRanker

        return CohereReRanker(config)
    elif config.reranking.reranker_type == "llm":
        from .llm_reranker import LLMReRanker

        return LLMReRanker(config)

    # Extract valid types from the Literal type annotation
    from ...config import RerankingConfig

    reranker_type_field = RerankingConfig.model_fields["reranker_type"]
    reranker_types = get_args(reranker_type_field.annotation)
    raise ValueError(f"Invalid re-ranker type {config.reranking.reranker_type!r}. Accepted types are {reranker_types}")
