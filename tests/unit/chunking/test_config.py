from unittest.mock import patch

import pytest
from pydantic import ValidationError

from context_retriever.rag.chunking.config import ChunkingConfig


@pytest.mark.parametrize("chunk_size,chunk_overlap", [(200, 500), (500, 500)])
def test_chunk_overlap_must_be_strictly_less_than_chunk_size(chunk_size, chunk_overlap):
    with pytest.raises(ValidationError, match="chunk_overlap"):
        ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_env_prefix_is_respected(monkeypatch):
    """RAG__CHUNKING__* env vars are picked up by the config."""
    monkeypatch.setenv("RAG__CHUNKING__CHUNK_SIZE", "500")
    monkeypatch.setenv("RAG__CHUNKING__CHUNK_OVERLAP", "50")
    config = ChunkingConfig()
    assert config.chunk_size == 500
    assert config.chunk_overlap == 50


def test_validate_llm_provider_not_called_when_augmented_metadata_disabled():
    with patch.object(ChunkingConfig, "_validate_chat_model_provider") as mock_validate:
        ChunkingConfig(enable_augmented_metadata=False)
    mock_validate.assert_not_called()


def test_validate_llm_provider_called_when_augmented_metadata_enabled():
    with patch.object(ChunkingConfig, "_validate_chat_model_provider") as mock_validate:
        ChunkingConfig(enable_augmented_metadata=True)
    mock_validate.assert_called_once()
