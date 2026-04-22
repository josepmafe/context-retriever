"""
Tests for AugmentedMetadataGenerator (chunking/content_generator.py).

Covers:
- write_chunk_summary returns the LLM response's .content attribute
- infer_chunk_topics returns None (placeholder implementation)
- chat_model is lazily initialized via init_chat_model
- chat_model is initialized only once across multiple accesses
"""

from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

from context_retriever.rag.chunking.augmented_metadata_generator import AugmentedMetadataGenerator


@pytest.fixture
def generator() -> AugmentedMetadataGenerator:
    return AugmentedMetadataGenerator(
        model_name="gpt-4o",
        model_provider="openai",
        api_key=SecretStr("test-key"),
    )


def test_write_chunk_summary_returns_response_content(generator):
    mock_response = MagicMock()
    mock_response.content = "A concise summary."
    with patch.object(generator, "_write_chunk_summary", return_value=mock_response):
        result = generator.write_chunk_summary("Some chunk text here.")
    assert result == "A concise summary."


def test_infer_chunk_topics_returns_none(generator):
    result = generator.infer_chunk_topics("Any chunk text here.")
    assert result is None


def test_chat_model_is_lazily_initialized(generator):
    assert generator._chat_model is None
    with patch("context_retriever.rag._shared.content_generator.init_chat_model", return_value=MagicMock()):
        _ = generator.chat_model
    assert generator._chat_model is not None


def test_chat_model_is_initialized_only_once(generator):
    with patch(
        "context_retriever.rag._shared.content_generator.init_chat_model",
        return_value=MagicMock(),
    ) as mock_init:
        _ = generator.chat_model
        _ = generator.chat_model
    mock_init.assert_called_once()


def test_write_chunk_summary_private_invokes_chat_model(generator):
    # Set a mock as chat_model to avoid any API call; LCEL wraps a callable
    # mock in RunnableLambda, so the mock gets called as a function.
    generator._chat_model = MagicMock()
    generator._write_chunk_summary("Some chunk text.")
    generator._chat_model.assert_called_once()


def test_infer_chunk_topics_private_raises_not_implemented(generator):
    with pytest.raises(NotImplementedError):
        generator._infer_chunk_topics("Any chunk text.")
