import pytest
from pydantic import ValidationError

from context_retriever.rag.vector_search.config import MultiQueryConfig
from context_retriever.rag.vector_search.config import RerankingConfig
from context_retriever.rag.vector_search.config import VectorSearchConfig


# ---------------------------------------------------------------------------
# MultiQueryConfig — API key fallback chain
# ---------------------------------------------------------------------------


def test_multi_query_env_prefix_is_respected(monkeypatch):
    monkeypatch.setenv("RAG__VECTOR_SEARCH__MULTI_QUERY__MODEL_NAME", "gpt-4o")
    monkeypatch.setenv("RAG__VECTOR_SEARCH__MULTI_QUERY__N_ALTERNATIVE_QUERIES", "5")
    config = MultiQueryConfig()
    assert config.model_name == "gpt-4o"
    assert config.n_alternative_queries == 5


def test_multi_query_provider_api_key_falls_back_to_global(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("RAG__VECTOR_SEARCH__MULTI_QUERY__OPENAI_API_KEY", raising=False)
    config = MultiQueryConfig()
    assert config.provider_api_key.get_secret_value() == "test-key"


def test_multi_query_prefixed_api_key_takes_priority_over_global(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "global-key")
    monkeypatch.setenv("RAG__VECTOR_SEARCH__MULTI_QUERY__OPENAI_API_KEY", "override-key")
    config = MultiQueryConfig()
    assert config.provider_api_key.get_secret_value() == "override-key"


def test_multi_query_provider_api_key_raises_when_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RAG__VECTOR_SEARCH__MULTI_QUERY__OPENAI_API_KEY", raising=False)
    config = MultiQueryConfig()
    with pytest.raises(ValueError, match="API key for openai not found"):
        _ = config.provider_api_key


# ---------------------------------------------------------------------------
# RerankingConfig — provider/type validation and API key fallback
# ---------------------------------------------------------------------------


def test_reranking_env_prefix_is_respected(monkeypatch):
    monkeypatch.setenv("RAG__VECTOR_SEARCH__RERANKING__RERANKER_TYPE", "llm")
    monkeypatch.setenv("RAG__VECTOR_SEARCH__RERANKING__MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RAG__VECTOR_SEARCH__RERANKING__TOP_K", "20")
    config = RerankingConfig()
    assert config.reranker_type == "llm"
    assert config.model_provider == "openai"
    assert config.top_k == 20


def test_cross_encoder_requires_cohere():
    with pytest.raises(ValidationError, match="valid provider"):
        RerankingConfig(reranker_type="cross-encoder", model_provider="openai")


def test_llm_reranker_requires_openai():
    with pytest.raises(ValidationError, match="valid provider"):
        RerankingConfig(reranker_type="llm", model_provider="cohere")


def test_cross_encoder_cohere_is_valid():
    config = RerankingConfig(reranker_type="cross-encoder", model_provider="cohere")
    assert config.reranker_type == "cross-encoder"


def test_llm_reranker_openai_is_valid():
    config = RerankingConfig(reranker_type="llm", model_provider="openai")
    assert config.reranker_type == "llm"


def test_reranking_provider_api_key_falls_back_to_global(monkeypatch):
    monkeypatch.delenv("RAG__VECTOR_SEARCH__RERANKING__COHERE_API_KEY", raising=False)
    monkeypatch.setenv("COHERE_API_KEY", "test-cohere-key")
    config = RerankingConfig()
    assert config.provider_api_key.get_secret_value() == "test-cohere-key"


def test_reranking_prefixed_api_key_takes_priority_over_global(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "global-key")
    monkeypatch.setenv("RAG__VECTOR_SEARCH__RERANKING__COHERE_API_KEY", "override-key")
    config = RerankingConfig()
    assert config.provider_api_key.get_secret_value() == "override-key"


# ---------------------------------------------------------------------------
# VectorSearchConfig — computed fields and refactored structure
# ---------------------------------------------------------------------------


def test_effective_top_k_uses_top_k_when_reranking_disabled():
    config = VectorSearchConfig(enable_reranking=False, top_k=5)
    assert config.effective_top_k == 5


def test_effective_top_k_uses_reranking_top_k_when_enabled(monkeypatch):
    monkeypatch.setenv("RAG__VECTOR_SEARCH__RERANKING__TOP_K", "15")
    config = VectorSearchConfig(enable_reranking=True)
    assert config.effective_top_k == 15


def test_flat_reranking_fields_were_removed():
    config = VectorSearchConfig()
    assert not hasattr(config, "reranking_model_provider")
    assert not hasattr(config, "reranking_model_name")
    assert not hasattr(config, "reranking_top_k")
    assert not hasattr(config, "reranker_type")


def test_flat_multi_query_fields_were_removed():
    config = VectorSearchConfig()
    assert not hasattr(config, "multi_query_model_provider")
    assert not hasattr(config, "multi_query_model_name")
    assert not hasattr(config, "n_alternative_queries")
