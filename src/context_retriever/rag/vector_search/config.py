import logging
from typing import Literal

from pydantic import Field, SecretStr, computed_field, model_validator
from pydantic_settings import SettingsConfigDict

from .._shared.config import CommonConfig


logger = logging.getLogger(__name__)


class MultiQueryConfig(CommonConfig):
    """Configuration for multi-query generation, i.e., create alternative queries semantically similar to a given one."""

    model_config = SettingsConfigDict(
        env_prefix="rag__vector_search__multi_query__", env_file=".env", extra="ignore", frozen=True
    )

    model_provider: Literal["openai"] = Field(
        default="openai",
        description="The provider of the model used to generate the alternative queries.",
    )
    model_name: str = Field(
        default="gpt-5-nano",
        description="The name of the model used to generate the alternative queries.",
    )
    n_alternative_queries: int = Field(
        default=3,
        description="The number of alternative queries to generate from the original query.",
    )
    max_retries: int = Field(
        default=3,
        description="Number of attempts before giving up on a failed multi-query API call.",
    )

    @computed_field
    @property
    def provider_api_key(self) -> SecretStr:
        """API key for the multi-query model provider."""
        return self._get_api_key_for_provider(self.model_provider)


class RerankingConfig(CommonConfig):
    """Configuration for re-ranking retrieved documents."""

    model_config = SettingsConfigDict(
        env_prefix="rag__vector_search__reranking__", env_file=".env", extra="ignore", frozen=True
    )

    reranker_type: Literal["cross-encoder", "llm"] = Field(
        default="cross-encoder",
        description="The type of reranker to use.",
    )
    model_provider: Literal["cohere", "openai"] = Field(
        default="cohere",
        description="The provider of the model used to re-rank the retrieved documents.",
    )
    model_name: str = Field(
        default="rerank-v4.0-fast",
        description="The name of the model used to re-rank the retrieved documents.",
    )
    top_k: int = Field(
        default=10,
        description="The number of candidate documents to retrieve before re-ranking.",
    )
    model_temperature: float = Field(
        default=0,
        description="Temperature for the re-ranking model. Only used for LLM-based rerankers.",
    )
    max_retries: int = Field(
        default=3,
        description="Number of attempts before giving up on a failed reranking API call.",
    )

    _reranker_type2provider_map = {
        "cross-encoder": ("cohere",),
        "llm": ("openai",),
    }

    @model_validator(mode="after")
    def validate_reranking_settings(self) -> "RerankingConfig":
        valid_providers = self._reranker_type2provider_map[self.reranker_type]
        if self.model_provider not in valid_providers:
            raise ValueError(f"The valid provider(s) for {self.reranker_type!r} re-rankers are {valid_providers}")
        return self

    @computed_field
    @property
    def provider_api_key(self) -> SecretStr:
        """API key for the reranking model provider."""
        return self._get_api_key_for_provider(self.model_provider)


class VectorSearchConfig(CommonConfig):
    """Configuration for vector search, i.e., adding and retrieving documents from a vector store."""

    model_config = SettingsConfigDict(env_prefix="rag__vector_search__", env_file=".env", extra="ignore", frozen=True)

    vector_store_type: Literal["chromadb"] = Field(
        default="chromadb",
        description="The type of the vector store used for vector search",
    )
    collection_name: str = Field(
        default="session_documents",
        description="The name of the collection in the vector store to store the document chunks",
    )
    embedding_model_provider: Literal["cohere", "openai"] = Field(
        default="openai",
        description="The provider of the model used to generate the embeddings",
    )
    embedding_model_name: str = Field(
        default="text-embedding-3-small",
        description="The name of the model used to generate the embeddings",
    )
    embedding_max_retries: int = Field(
        default=3,
        description="Number of attempts before giving up on a failed embedding API call.",
    )
    top_k: int = Field(
        default=3,
        description="The number of documents to return to the user",
    )

    enable_multi_query: bool = Field(
        default=False,
        description="Whether to enable multi-query retrieval",
    )
    multi_query: MultiQueryConfig = Field(
        default_factory=MultiQueryConfig,
        description="Configuration for multi-query retrieval",
    )

    enable_reranking: bool = Field(
        default=False,
        description="Whether to enable re-ranking of the retrieved documents",
    )
    reranking: RerankingConfig = Field(
        default_factory=RerankingConfig,
        description="Configuration for re-ranking",
    )

    @model_validator(mode="after")
    def validate_llm_provider(self) -> "VectorSearchConfig":
        if self.enable_multi_query:
            self._validate_chat_model_provider(
                model_provider_name=self.multi_query.model_provider,
                model_name=self.multi_query.model_name,
            )
        if self.enable_reranking and self.reranking.reranker_type == "llm":
            self._validate_chat_model_provider(
                model_provider_name=self.reranking.model_provider,
                model_name=self.reranking.model_name,
            )
        return self

    @computed_field
    @property
    def embedding_provider_api_key(self) -> SecretStr:
        """API key for the embedding model provider."""
        return self._get_api_key_for_provider(self.embedding_model_provider)

    @computed_field
    @property
    def effective_top_k(self) -> int:
        """Effective number of candidate documents to retrieve."""
        return self.reranking.top_k if self.enable_reranking else self.top_k
