from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .chunking.config import ChunkingConfig
from .parsing.config import ParsingConfig
from .vector_search.config import VectorSearchConfig


class RAGConfig(BaseSettings):
    """Configuration for RAG."""

    model_config = SettingsConfigDict(extra="forbid", frozen=True)

    parsing: ParsingConfig = Field(
        default_factory=ParsingConfig,
        description="The configuration for the parsing step.",
    )
    chunking: ChunkingConfig = Field(
        default_factory=ChunkingConfig,
        description="The configuration for the chunking step.",
    )

    vector_search: VectorSearchConfig = Field(
        default_factory=VectorSearchConfig,
        description="The configuration for the vector search step.",
    )
