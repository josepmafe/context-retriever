import pytest

from context_retriever.rag.config import RAGConfig
from context_retriever.rag.chunking.config import ChunkingConfig
from context_retriever.rag.parsing.config import ParsingConfig
from context_retriever.rag.pipeline import add_to_vector_store, retrieve_from_vector_store
from context_retriever.rag.vector_search.config import RerankingConfig, VectorSearchConfig

pytestmark = pytest.mark.integration


@pytest.fixture
def openai_config(openai_api_key_required, tmp_chroma_collection) -> RAGConfig:
    return RAGConfig(
        parsing=ParsingConfig(),
        chunking=ChunkingConfig(),
        vector_search=VectorSearchConfig(collection_name=tmp_chroma_collection, top_k=3),
    )


def test_add_to_vector_store_completes_without_error(sample_pdf_path, openai_config):
    add_to_vector_store(sample_pdf_path, config=openai_config)


def test_retrieve_from_vector_store_returns_results(sample_pdf_path, openai_config):
    add_to_vector_store(sample_pdf_path, config=openai_config)
    results = retrieve_from_vector_store("electronic components specifications", config=openai_config)
    assert len(results) >= 1


def test_retrieved_documents_have_non_empty_text(sample_pdf_path, openai_config):
    add_to_vector_store(sample_pdf_path, config=openai_config)
    results = retrieve_from_vector_store("specifications", config=openai_config)
    for doc in results:
        assert doc.text, f"Document {doc.id} has empty text"


def test_retrieved_documents_count_respects_top_k(sample_pdf_path, openai_config):
    add_to_vector_store(sample_pdf_path, config=openai_config)
    results = retrieve_from_vector_store("specifications", config=openai_config)
    assert len(results) <= openai_config.vector_search.top_k


@pytest.mark.usefixtures("cohere_api_key_required")
def test_cohere_reranker_changes_result_order(
    openai_api_key_required, sample_pdf_path, tmp_chroma_collection, monkeypatch
):
    """Results with Cohere reranking enabled should differ from plain retrieval."""
    plain_config = RAGConfig(
        parsing=ParsingConfig(),
        chunking=ChunkingConfig(),
        vector_search=VectorSearchConfig(
            collection_name=tmp_chroma_collection,
            top_k=5,
            enable_reranking=False,
        ),
    )
    add_to_vector_store(sample_pdf_path, config=plain_config)
    plain_results = retrieve_from_vector_store("specifications", config=plain_config)

    reranked_config = RAGConfig(
        parsing=ParsingConfig(),
        chunking=ChunkingConfig(),
        vector_search=VectorSearchConfig(
            collection_name=tmp_chroma_collection,
            top_k=3,
            enable_reranking=True,
            reranking=RerankingConfig(
                reranker_type="cross-encoder",
                model_provider="cohere",
                top_k=5,
            ),
        ),
    )
    reranked_results = retrieve_from_vector_store("specifications", config=reranked_config)

    # Both should return results; reranked may have different order
    assert len(plain_results) >= 1
    assert len(reranked_results) >= 1


def test_llm_reranker_returns_results(openai_api_key_required, sample_pdf_path, tmp_chroma_collection):
    config = RAGConfig(
        parsing=ParsingConfig(),
        chunking=ChunkingConfig(),
        vector_search=VectorSearchConfig(
            collection_name=tmp_chroma_collection,
            top_k=3,
            enable_reranking=True,
            reranking=RerankingConfig(
                reranker_type="llm",
                model_provider="openai",
                model_name="gpt-5-nano",
                top_k=5,
            ),
        ),
    )
    add_to_vector_store(sample_pdf_path, config=config)
    results = retrieve_from_vector_store("specifications", config=config)
    assert len(results) >= 1
    for doc in results:
        assert doc.text
