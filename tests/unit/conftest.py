"""Unit-level fixtures: mock factories and mock LLM."""

from unittest.mock import MagicMock

import pytest

from context_retriever.rag.parsing.config import ParsingConfig
from context_retriever.rag.chunking.config import ChunkingConfig
from context_retriever.rag.vector_search.config import VectorSearchConfig


@pytest.fixture
def parsing_config() -> ParsingConfig:
    return ParsingConfig()


@pytest.fixture
def chunking_config() -> ChunkingConfig:
    return ChunkingConfig()


@pytest.fixture
def vector_search_config(monkeypatch) -> VectorSearchConfig:
    """VectorSearchConfig with a fake OpenAI API key so computed fields resolve."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    return VectorSearchConfig()


@pytest.fixture
def mock_llm():
    """A MagicMock standing in for any LangChain chat model."""
    return MagicMock()
