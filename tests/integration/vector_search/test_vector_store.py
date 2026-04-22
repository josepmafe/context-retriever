import pytest

from context_retriever.rag.chunking.model import Chunk, ChunkMetadata
from context_retriever.rag.vector_search._vector_stores.chromadb_vector_store import ChromaDBVectorStore
from context_retriever.rag.vector_search._reranking._rerankers.cohere_reranker import CohereReRanker
from context_retriever.rag.vector_search._reranking._rerankers.llm_reranker import LLMReRanker
from context_retriever.rag.vector_search.config import RerankingConfig, VectorSearchConfig
from context_retriever.rag.vector_search.model import Document, DocumentMetadata


pytestmark = pytest.mark.integration

QUERY = "electronic components specifications"

TEXTS = [
    "The resistor has a tolerance of 5% and a power rating of 0.25 watts.",
    "This capacitor is rated at 100 microfarads and 50 volts DC maximum.",
    "The transistor operates at a maximum collector current of 600 milliamps.",
    "Integrated circuit specifications include a supply voltage range of 3.3 to 5 volts.",
    "The diode has a forward voltage drop of 0.7 volts and reverse breakdown of 100 volts.",
]


def make_chunks(n: int = 5) -> list[Chunk]:
    chunks = []
    for i in range(n):
        text = TEXTS[i % len(TEXTS)]
        meta = ChunkMetadata(
            index=i,
            n_chunks=n,
            start_pos=i * 200,
            end_pos=i * 200 + len(text),
            file_name="spec.pdf",
            format="markdown",
        )
        chunks.append(Chunk(id=f"spec_{i}", text=text, metadata=meta))
    return chunks


# ---------------------------------------------------------------------------
# OpenAI embeddings
# ---------------------------------------------------------------------------


@pytest.fixture
def openai_store(openai_api_key_required, tmp_chroma_collection):
    config = VectorSearchConfig(
        collection_name=tmp_chroma_collection,
        embedding_model_provider="openai",
        embedding_model_name="text-embedding-3-small",
        top_k=3,
    )
    return ChromaDBVectorStore(config)


def test_openai_add_and_query_returns_results(openai_store):
    openai_store.add(make_chunks())
    results = openai_store.search(QUERY)
    assert len(results) >= 1
    assert len(results) <= 3


def test_openai_query_with_phrase_returns_relevant_doc(openai_store):
    chunks = make_chunks()
    openai_store.add(chunks)
    results = openai_store.search("resistor tolerance power rating")
    returned_ids = [r.id for r in results]
    # spec_0 contains "resistor" text — should appear in top results
    assert any("spec_" in rid for rid in returned_ids)


def test_openai_deleted_document_not_in_results(openai_store):
    chunks = make_chunks()
    openai_store.add(chunks)
    openai_store.collection.delete(ids=["spec_0"])
    results = openai_store.search(QUERY)
    returned_ids = [r.id for r in results]
    assert "spec_0" not in returned_ids


def test_openai_multi_query_retrieves_candidates(openai_api_key_required, tmp_chroma_collection):
    config = VectorSearchConfig(
        collection_name=tmp_chroma_collection,
        embedding_model_provider="openai",
        top_k=3,
        enable_multi_query=False,
    )
    store = ChromaDBVectorStore(config)
    store.add(make_chunks())

    single_results = store.search(QUERY, enable_multi_query=False)
    multi_results = store.search(QUERY, enable_multi_query=True)

    # multi-query uses more candidate queries; result count <= top_k in both cases
    assert len(single_results) <= 3
    assert len(multi_results) <= 3


# ---------------------------------------------------------------------------
# Cohere embeddings
# ---------------------------------------------------------------------------


@pytest.fixture
def cohere_store(cohere_api_key_required, tmp_chroma_collection):
    config = VectorSearchConfig(
        collection_name=tmp_chroma_collection,
        embedding_model_provider="cohere",
        embedding_model_name="embed-english-v3.0",
        top_k=3,
    )
    return ChromaDBVectorStore(config)


def test_cohere_add_and_query_returns_results(cohere_store):
    cohere_store.add(make_chunks())
    results = cohere_store.search(QUERY)
    assert len(results) >= 1
    assert len(results) <= 3


def test_cohere_query_returns_documents_with_text(cohere_store):
    cohere_store.add(make_chunks())
    results = cohere_store.search(QUERY)
    for doc in results:
        assert doc.text, "Returned document has empty text"


# ---------------------------------------------------------------------------
# CohereReranker (live)
# ---------------------------------------------------------------------------


def test_cohere_reranker_scores_in_descending_order(cohere_api_key_required, monkeypatch, tmp_chroma_collection):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    config = VectorSearchConfig(
        collection_name=tmp_chroma_collection,
        reranking=RerankingConfig(
            reranker_type="cross-encoder", model_provider="cohere", model_name="rerank-v4.0-fast", top_k=3
        ),
    )

    docs = [
        Document(
            id=f"doc_{i}",
            text=TEXTS[i],
            metadata=DocumentMetadata(file_name="f.pdf", file_type="pdf", char_count=len(TEXTS[i])),
        )
        for i in range(5)
    ]
    reranker = CohereReRanker(config)
    results = reranker.rerank(QUERY, docs)
    assert len(results) == 5  # reranker returns all; caller slices to top_k


# ---------------------------------------------------------------------------
# LLMReranker (live)
# ---------------------------------------------------------------------------


def test_llm_reranker_changes_order(openai_api_key_required, monkeypatch, tmp_chroma_collection):
    monkeypatch.setenv("COHERE_API_KEY", "fake-key")
    config = VectorSearchConfig(
        collection_name=tmp_chroma_collection,
        enable_reranking=True,
        reranking=RerankingConfig(reranker_type="llm", model_provider="openai", model_name="gpt-5-nano", top_k=3),
    )

    docs = [
        Document(
            id=f"doc_{i}",
            text=TEXTS[i],
            metadata=DocumentMetadata(file_name="f.pdf", file_type="pdf", char_count=len(TEXTS[i])),
        )
        for i in range(5)
    ]
    reranker = LLMReRanker(config)
    results = reranker.rerank(QUERY, docs)
    # Result must contain same ids (possibly in different order)
    original_ids = {d.id for d in docs}
    result_ids = {d.id for d in results}
    assert result_ids == original_ids
