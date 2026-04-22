import logging
from typing import Literal

from pydantic import Field, SecretStr, computed_field, model_validator
from pydantic_settings import SettingsConfigDict

from .._shared.config import CommonConfig


logger = logging.getLogger(__name__)


class AugmentedMetadataConfig(CommonConfig):
    """Configuration for the augmented metadata generation, e.g., chunk summarization."""

    model_config = SettingsConfigDict(
        env_prefix="rag__chunking__augmented_metadata__", env_file=".env", extra="ignore", frozen=True
    )

    model_provider: Literal["openai"] = Field(
        default="openai",
        description="The provider of the model used to generate the augmented metadata",
    )
    model_name: str = Field(
        default="gpt-5-nano",
        description="The name of the model used to generate the augmented metadata",
    )
    max_retries: int = Field(
        default=3,
        description="Number of attempts before giving up on a failed augmented metadata API call.",
    )

    @computed_field
    @property
    def provider_api_key(self) -> SecretStr:
        """API key for the augmented metadata model provider."""
        return self._get_api_key_for_provider(self.model_provider)


class ChunkingConfig(CommonConfig):
    """Configuration for chunking, i.e., splitting the parsed content."""

    model_config = SettingsConfigDict(env_prefix="rag__chunking__", env_file=".env", extra="ignore", frozen=True)

    chunker_type: Literal["markdown"] = Field(
        default="markdown",
        description="The type of chunker to use",
    )

    chunk_size: int = Field(
        default=1_000,
        description="The number of tokens in each chunk. Must be a positive integer.",
    )
    chunk_overlap: int = Field(
        default=200,
        description="The number of tokens to overlap between chunks. Must be a positive integer, and smaller than `chunk_size`",
    )

    enable_augmented_metadata: bool = Field(
        default=False,
        description="Whether to enable augmented metadata generation for each chunk (e.g. summaries, topics, etc.)",
    )
    augmented_metadata: AugmentedMetadataConfig = Field(
        default_factory=AugmentedMetadataConfig,
        description="Configuration for the augmented metadata generation",
    )

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> "ChunkingConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(f"chunk_overlap ({self.chunk_overlap}) must be less than chunk_size ({self.chunk_size})")
        return self

    @model_validator(mode="after")
    def validate_llm_provider(self) -> "ChunkingConfig":
        if self.enable_augmented_metadata:
            self._validate_chat_model_provider(
                model_provider_name=self.augmented_metadata.model_provider,
                model_name=self.augmented_metadata.model_name,
            )
        return self
