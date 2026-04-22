from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import chromadb
from chromadb.api.types import Embeddable, Embeddings

from context_retriever.rag.chunking.model import Chunk, ChunkMetadata
from context_retriever.rag.vector_search._vector_stores import get_vector_store
from context_retriever.rag.vector_search._vector_stores.chromadb_vector_store import ChromaDBVectorStore
from context_retriever.rag.vector_search.config import VectorSearchConfig


class FakeEmbeddingFunction(chromadb.EmbeddingFunction[Embeddable]):
    """Deterministic embedding function that returns fixed vectors."""

    def __init__(self) -> None:
        pass

    def __call__(self, input: Embeddable) -> Embeddings:
        return [np.array([0.1 * (i + 1)] * 8, dtype=np.float32) for i, _ in enumerate(input)]

    @staticmethod
    def name() -> str:
        return "fake-embeddings"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "FakeEmbeddingFunction":  # noqa: ARG004
        del config
        return FakeEmbeddingFunction()


def make_chunk(idx: int, text: str, n_chunks: int = 5) -> Chunk:
    meta = ChunkMetadata(
        index=idx,
        n_chunks=n_chunks,
        start_pos=idx * 200,
        end_pos=idx * 200 + len(text),
        file_name="test.pdf",
        format="markdown",
    )
    return Chunk(id=f"test_{idx}", text=text, metadata=meta)


@pytest.fixture
def vector_store(monkeypatch) -> ChromaDBVectorStore:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    config = VectorSearchConfig(top_k=3)
    store = ChromaDBVectorStore(config)
    fake_ef = FakeEmbeddingFunction()
    # Bypass _get_embedding_function to avoid real API calls
    store._collection = store.client.get_or_create_collection("test_unit", embedding_function=fake_ef)
    return store


def test_add_increases_collection_count(vector_store):
    chunks = [make_chunk(i, f"Document chunk number {i} with enough text to pass validation." * 2) for i in range(3)]
    vector_store.add(chunks)
    assert vector_store.collection.count() == 3


def test_search_returns_at_most_top_k_results(vector_store):
    chunks = [
        make_chunk(i, f"This is document chunk {i} about artificial intelligence and machine learning." * 2)
        for i in range(5)
    ]
    vector_store.add(chunks)
    results = vector_store.search("artificial intelligence")
    assert len(results) <= vector_store.config.top_k


def test_search_returns_list(vector_store):
    chunks = [make_chunk(i, f"Some document text for chunk {i} with plenty of content here." * 2) for i in range(2)]
    vector_store.add(chunks)
    results = vector_store.search("document text")
    assert isinstance(results, list)


def test_deleted_document_not_returned_in_search(vector_store):
    chunks = [
        make_chunk(0, "Machine learning is a subfield of artificial intelligence." * 3),
        make_chunk(1, "Python is a popular programming language for data science." * 3),
        make_chunk(2, "Neural networks are inspired by the human brain structure." * 3),
        make_chunk(3, "Deep learning uses multiple layers of neural networks." * 3),
    ]
    vector_store.add(chunks)

    # Delete the first document
    vector_store.collection.delete(ids=["test_0"])

    results = vector_store.search("machine learning artificial intelligence")
    returned_ids = [doc.id for doc in results]
    assert "test_0" not in returned_ids


# ---------------------------------------------------------------------------
# get_vector_store factory
# ---------------------------------------------------------------------------


def test_get_vector_store_returns_chromadb_for_default_config(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    store = get_vector_store(VectorSearchConfig())
    assert isinstance(store, ChromaDBVectorStore)


def test_get_vector_store_raises_for_unsupported_type():
    mock_config = MagicMock()
    mock_config.vector_store_type = "qdrant"
    with pytest.raises(ValueError, match="qdrant"):
        get_vector_store(mock_config)


# ---------------------------------------------------------------------------
# ChromaDBVectorStore._generate_alternative_queries
# ---------------------------------------------------------------------------


def test_generate_alternative_queries_returns_queries_when_count_matches(vector_store):
    mock_gen = MagicMock()
    mock_gen.generate_alternative_queries.return_value = ["alt1", "alt2", "alt3"]
    vector_store._multi_query_generator = mock_gen

    result = vector_store._generate_alternative_queries("my query")

    assert result == ["alt1", "alt2", "alt3"]


def test_generate_alternative_queries_raises_after_exhausting_retries_on_count_mismatch(vector_store):
    mock_gen = MagicMock()
    mock_gen.generate_alternative_queries.return_value = ["alt1"]  # 1 ≠ n_alternative_queries=3
    vector_store._multi_query_generator = mock_gen

    with pytest.raises(ValueError, match="Expected 3"):
        vector_store._generate_alternative_queries("my query")

    assert mock_gen.generate_alternative_queries.call_count == vector_store.config.multi_query.max_retries


# ---------------------------------------------------------------------------
# ChromaDBVectorStore._rerank_retrieved_docs
# ---------------------------------------------------------------------------


def test_rerank_retrieved_docs_delegates_to_reranker(vector_store):
    docs = [MagicMock(id=f"doc_{i}") for i in range(3)]
    reversed_docs = list(reversed(docs))

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = reversed_docs
    vector_store._reranker = mock_reranker

    result = vector_store._rerank_retrieved_docs("query", docs)

    mock_reranker.rerank.assert_called_once_with("query", docs)
    assert result is reversed_docs


# ---------------------------------------------------------------------------
# ChromaDBVectorStore._get_or_create_collection
# ---------------------------------------------------------------------------


def test_get_or_create_collection_uses_existing_collection(vector_store):
    mock_collection = MagicMock()
    with patch.object(vector_store, "_get_embedding_function", return_value=MagicMock()):
        with patch.object(vector_store.client, "get_collection", return_value=mock_collection):
            result = vector_store._get_or_create_collection()
    assert result is mock_collection


def test_get_or_create_collection_creates_new_when_not_found(vector_store):
    mock_collection = MagicMock()
    with patch.object(vector_store, "_get_embedding_function", return_value=MagicMock()):
        with patch.object(
            vector_store.client,
            "get_collection",
            side_effect=chromadb.errors.NotFoundError("not found"),
        ):
            with patch.object(vector_store.client, "create_collection", return_value=mock_collection):
                result = vector_store._get_or_create_collection()
    assert result is mock_collection


# ---------------------------------------------------------------------------
# ChromaDBVectorStore._get_embedding_function
# ---------------------------------------------------------------------------


def test_get_embedding_function_calls_openai_class_for_openai_provider(vector_store):
    with patch(
        "context_retriever.rag.vector_search._vector_stores.chromadb_vector_store.CustomOpenAIEmbeddingFunction"
    ) as mock_cls:
        mock_cls.return_value = MagicMock()
        vector_store._get_embedding_function()
    mock_cls.assert_called_once()


def test_get_embedding_function_calls_cohere_class_for_cohere_provider(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "fake-cohere-key")
    config = VectorSearchConfig(embedding_model_provider="cohere")
    store = ChromaDBVectorStore(config)
    with patch(
        "context_retriever.rag.vector_search._vector_stores.chromadb_vector_store.CustomCohereEmbeddingFunction"
    ) as mock_cls:
        mock_cls.return_value = MagicMock()
        store._get_embedding_function()
    mock_cls.assert_called_once()


def test_get_embedding_function_raises_for_unsupported_provider(vector_store):
    mock_config = MagicMock()
    mock_config.embedding_model_provider = "bedrock"
    vector_store.config = mock_config
    with pytest.raises(ValueError, match="bedrock"):
        vector_store._get_embedding_function()
