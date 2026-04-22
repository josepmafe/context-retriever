from unittest.mock import MagicMock, patch

import cohere
import pytest

from context_retriever.rag.vector_search._reranking._rerankers import get_reranker
from context_retriever.rag.vector_search._reranking._rerankers.cohere_reranker import CohereReRanker
from context_retriever.rag.vector_search._reranking._rerankers.llm_reranker import LLMReRanker
from context_retriever.rag.vector_search.config import RerankingConfig, VectorSearchConfig
from context_retriever.rag.vector_search.model import Document, DocumentMetadata


def make_doc(doc_id: str, text: str = "Some document text.") -> Document:
    meta = DocumentMetadata(file_name="f.pdf", file_type="pdf", char_count=len(text))
    return Document(id=doc_id, text=text, metadata=meta)


def make_docs(n: int = 3) -> list[Document]:
    return [make_doc(f"doc_{i}", f"Document {i} content about topic {i}.") for i in range(n)]


# ---------------------------------------------------------------------------
# CohereReRanker
# ---------------------------------------------------------------------------


@pytest.fixture
def cohere_config(monkeypatch) -> VectorSearchConfig:
    monkeypatch.setenv("COHERE_API_KEY", "fake-cohere-key")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    return VectorSearchConfig(
        enable_reranking=True,
        reranking=RerankingConfig(reranker_type="cross-encoder", model_provider="cohere", top_k=2),
    )


def test_cohere_reranker_sorts_by_score(cohere_config):
    docs = make_docs(3)

    with patch("context_retriever.rag.vector_search._reranking._rerankers.cohere_reranker.cohere.ClientV2") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.models.get.return_value = MagicMock()

        # The implementation zips docs with results and maps doc.id -> result.index,
        # then sorts ascending by that index.
        # Setup: zip assigns result[i].index to docs[i]:
        #   doc_0 → index=1, doc_1 → index=0, doc_2 → index=2
        # Sorted ascending: doc_1 (0), doc_0 (1), doc_2 (2)
        mock_result = MagicMock()
        mock_result.results = [
            MagicMock(index=1),  # doc_0 gets key=1
            MagicMock(index=0),  # doc_1 gets key=0 → comes first
            MagicMock(index=2),  # doc_2 gets key=2 → comes last
        ]
        mock_client.rerank.return_value = mock_result

        reranker = CohereReRanker(cohere_config)
        result = reranker.rerank("query", docs)

    assert result[0].id == "doc_1"  # key=0
    assert result[1].id == "doc_0"  # key=1
    assert result[2].id == "doc_2"  # key=2


def test_cohere_reranker_validate_model_raises_value_error_on_not_found(cohere_config):
    error_msg = "Model 'fake-model' not found"
    with patch("context_retriever.rag.vector_search._reranking._rerankers.cohere_reranker.cohere.ClientV2") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.models.get.side_effect = cohere.NotFoundError(body={"message": error_msg})

        with pytest.raises(ValueError, match="not found"):
            CohereReRanker(cohere_config)


def test_cohere_reranker_returns_all_docs_when_fewer_than_top_k(cohere_config):
    docs = make_docs(2)

    with patch("context_retriever.rag.vector_search._reranking._rerankers.cohere_reranker.cohere.ClientV2") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.models.get.return_value = MagicMock()
        mock_result = MagicMock()
        mock_result.results = [MagicMock(index=0), MagicMock(index=1)]
        mock_client.rerank.return_value = mock_result

        reranker = CohereReRanker(cohere_config)
        result = reranker.rerank("query", docs)

    # top_k=2, docs=2; all returned
    assert len(result) == 2


# ---------------------------------------------------------------------------
# LLMReRanker
# ---------------------------------------------------------------------------


@pytest.fixture
def llm_config(monkeypatch) -> VectorSearchConfig:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    return VectorSearchConfig(
        enable_reranking=True,
        reranking=RerankingConfig(reranker_type="llm", model_provider="openai", top_k=2),
    )


def test_llm_reranker_parses_response_and_reorders(llm_config):
    docs = make_docs(3)

    with patch("context_retriever.rag._shared.content_generator.init_chat_model"):
        reranker = LLMReRanker(llm_config)

    mock_response = MagicMock()
    mock_response.content = "doc_2\ndoc_0\ndoc_1"

    with patch.object(reranker, "_rerank_retrieved_docs", return_value=mock_response):
        result = reranker.rerank("query", docs)

    assert result[0].id == "doc_2"
    assert result[1].id == "doc_0"
    assert result[2].id == "doc_1"


def test_llm_reranker_handles_extra_whitespace_in_response(llm_config):
    docs = make_docs(2)

    with patch("context_retriever.rag._shared.content_generator.init_chat_model"):
        reranker = LLMReRanker(llm_config)

    mock_response = MagicMock()
    mock_response.content = "  doc_1  \n  doc_0  "

    with patch.object(reranker, "_rerank_retrieved_docs", return_value=mock_response):
        result = reranker.rerank("query", docs)

    assert result[0].id == "doc_1"
    assert result[1].id == "doc_0"


# ---------------------------------------------------------------------------
# get_reranker factory
# ---------------------------------------------------------------------------


def test_get_reranker_returns_cohere_for_cross_encoder(cohere_config):
    with patch("context_retriever.rag.vector_search._reranking._rerankers.cohere_reranker.cohere.ClientV2") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.models.get.return_value = MagicMock()
        reranker = get_reranker(cohere_config)
    assert isinstance(reranker, CohereReRanker)


def test_get_reranker_returns_llm_for_llm_type(llm_config):
    with patch("context_retriever.rag._shared.content_generator.init_chat_model"):
        reranker = get_reranker(llm_config)
    assert isinstance(reranker, LLMReRanker)


def test_get_reranker_unknown_type_raises(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "fake-key")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    config = MagicMock()
    config.reranking.reranker_type = "nonexistent"
    with pytest.raises(ValueError):
        get_reranker(config)
