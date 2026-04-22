import functools
import pathlib
import tempfile
from typing import TYPE_CHECKING, Any

import streamlit as st

from context_retriever.rag import DocumentChunker, DocumentParser, RAGConfig, VectorStore

if TYPE_CHECKING:
    from streamlit.runtime.uploaded_file_manager import UploadedFile
    from context_retriever.rag.chunking.model import ChunkedDocument
    from context_retriever.rag.parsing.model import ParsedDocument


@functools.lru_cache
def get_config() -> "RAGConfig":
    return RAGConfig()


@st.cache_data(hash_funcs={RAGConfig: lambda c: c.parsing.model_dump_json()}, show_spinner=False)
def parse_file(config: RAGConfig, uploaded_file: "UploadedFile") -> "ParsedDocument":
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_fp = pathlib.Path(tmp_dir) / uploaded_file.name
        tmp_fp.write_bytes(uploaded_file.getvalue())
        parsed_document = DocumentParser(config=config.parsing).parse(tmp_fp)

    return parsed_document


@st.cache_data(hash_funcs={RAGConfig: lambda c: c.chunking.model_dump_json()}, show_spinner=False)
def chunk_document(config: RAGConfig, parsed_document: "ParsedDocument", **kwargs) -> "ChunkedDocument":
    return DocumentChunker(config=config.chunking).chunk_document(parsed_document, **kwargs)


@st.cache_data(hash_funcs={RAGConfig: lambda c: c.vector_search.model_dump_json()}, show_spinner=False)
def retrieve_chunks(config: RAGConfig, query: str, *, where: Any, enable_multi_query: bool, enable_reranking: bool):
    vector_store = VectorStore(config=config.vector_search)._get_vector_store()

    # mimic `search` method to inject streamlit interactive elements
    queries = [query]
    if enable_multi_query or vector_store.config.enable_multi_query:
        alternative_queries = vector_store._generate_alternative_queries(query)
        st.toast("Generated alternative queries")
        queries += alternative_queries

    retrieved_docs = vector_store._search_docs_for_queries(queries, where=where)
    st.toast("Searched vector store")

    if enable_reranking or vector_store.config.enable_reranking:
        retrieved_docs = vector_store._rerank_retrieved_docs(query, retrieved_docs)
        st.toast("Re-ranked retrieved chunks")

    return retrieved_docs[: vector_store.config.top_k]
