from dataclasses import dataclass
from typing import TYPE_CHECKING

import streamlit as st

from utils import app_state, error_handling, log_manager, rag_pipeline

if TYPE_CHECKING:
    from context_retriever.rag.config import RAGConfig


@dataclass
class SearchFormOutput:
    submitted: bool
    query: str
    search_file: str
    enable_multi_query: bool
    enable_reranking: bool


def main():
    st.set_page_config(page_title="Context Retriever - Retrieve chunks")

    st.title("Chunk retrieval from Vector store")
    st.markdown(
        """\
    Once the vector store is populated, we can search and retrieve chunks relevant for a given query.

    Just type your answer in the text area down below, and hit the "**Search**" button.
    """
    )

    try:
        config = app_state._get_config_from_app_state()
    except Exception:
        st.error("Error loading config")
        st.stop()

    document_names = app_state._get_document_names_from_app_state()
    disabled_flag = document_names is None

    st.sidebar.header("Search status")
    if disabled_flag:
        st.sidebar.badge("Pending file upload", color="gray")

    form_data = _generate_search_form(config, document_names, disabled_flag)

    if not form_data.submitted:
        st.sidebar.badge("Pending form submission", color="gray")
    elif form_data.submitted and not form_data.query:
        error_handling._handle_error("Submit a non-empty query", sidebar_msg="Invalid form input")
    else:
        with st.spinner("Searching..."):
            try:
                retrieved_chunks = rag_pipeline.retrieve_chunks(
                    config,
                    query=form_data.query,
                    where=(None if form_data.search_file == "All" else {"file_name": form_data.search_file}),
                    enable_multi_query=form_data.enable_multi_query,
                    enable_reranking=form_data.enable_reranking,
                )
            except Exception:
                error_handling._handle_error("Search failed", sidebar_msg="Retrieval failed")
            else:
                st.sidebar.success("Searching successful.")

        st.subheader("Retrieved chunks")
        for chunk in retrieved_chunks:
            with st.expander(chunk.id, expanded=True):
                with st.expander("chunk.text", expanded=False):
                    st.markdown(chunk.text)
                with st.expander("chunk.metadata", expanded=False):
                    st.json(chunk.metadata.model_dump())


def _generate_search_form(
    config: "RAGConfig", document_names: list[str] | None, disabled_flag: bool
) -> SearchFormOutput:
    disabled_help = "Go to the 'Add documents' tab and upload a file first."

    with st.form("search_form"):
        query = st.text_area(
            "Search query",
            placeholder=(disabled_help if disabled_flag else "Type your query here"),
            help="The app will retrieve chunks that are semantically similar to the input query",
            disabled=disabled_flag,
        )

        file_select_options = (document_names or []) + ["All"]
        search_file = st.selectbox(
            "Search in file(s)",
            options=file_select_options,
            help="Limit the search to the selected file(s).",
            disabled=disabled_flag,
        )

        col_1, col_2 = st.columns(2)
        with col_1:
            multi_query_disabled, multi_query_help = _resolve_multi_query(config)
            enable_multi_query = st.toggle(
                "Enable multi-query",
                help=multi_query_help,
                disabled=(disabled_flag or multi_query_disabled),
            )

        with col_2:
            reranking_disabled, reranking_help = _resolve_reranking(config)
            enable_reranking = st.toggle(
                "Enable re-ranking",
                help=reranking_help,
                disabled=(disabled_flag or reranking_disabled),
            )

        # Every form must have a submit button.
        submitted = st.form_submit_button(
            "Search", help=(disabled_help if disabled_flag else None), disabled=disabled_flag
        )

    return SearchFormOutput(
        submitted=submitted,
        query=query,
        search_file=search_file,
        enable_multi_query=enable_multi_query,
        enable_reranking=enable_reranking,
    )


def _resolve_multi_query(config: "RAGConfig") -> tuple[bool, str]:
    try:
        with log_manager._suppres_logs():
            _ = config.vector_search.multi_query.provider_api_key
    except ValueError:
        multi_query_disabled = True
        multi_query_help = (
            f"Set the {config.vector_search.multi_query.model_provider} API key to enable multi-query generation"
        )
    else:
        multi_query_disabled = False
        multi_query_help = (
            f"Generate {config.vector_search.multi_query.n_alternative_queries} alternative query(ies) to the given one, "
            "and retrieve chunks based on all of them. Note this makes the search slower."
        )

    return multi_query_disabled, multi_query_help


def _resolve_reranking(config: "RAGConfig") -> tuple[bool, str]:
    try:
        with log_manager._suppres_logs():
            _ = config.vector_search.reranking.provider_api_key
    except ValueError:
        reranking_disabled = True
        reranking_help = f"Set the {config.vector_search.reranking.model_provider} API key to enable re-ranking"
    else:
        reranking_disabled = False
        reranking_help = "Re-rank the raw retrieved chunks. Note this makes the search slower"

    return reranking_disabled, reranking_help


main()
