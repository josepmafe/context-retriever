import random
from typing import TYPE_CHECKING

import streamlit as st

from context_retriever.rag import VectorStore
from context_retriever.rag.parsing import DocumentTypes

from utils import app_state, error_handling, rag_pipeline

if TYPE_CHECKING:
    from streamlit.runtime.uploaded_file_manager import UploadedFile
    from context_retriever.rag.chunking.model import ChunkedDocument
    from context_retriever.rag.parsing.model import ParsedDocument


def main():
    st.set_page_config(page_title="Context Retriever - Add documents")

    st.title("Add documents to the vector store")
    st.markdown(
        """\
    The **vector store** is the repository where we store the file pieces after parsing and chunking the given file.

    The **parsing** process extracts the file content (text, tables, images, etc.), and the **chunking** cuts this raw
    content into meaningful pieces, or chunks.
    """
    )
    _, col_2 = st.columns(2)
    with col_2:
        with st.container(horizontal=True, horizontal_alignment="right"):
            enable_augmented_metadata = st.toggle(
                "Enable augmented metadata",
                value=False,
                disabled=True,
                help=(
                    "Create a summary and infer the topics of every document chunk. "
                    "Feature disabled here because it makes the chunking step very "
                    "slow (+2 seconds per chunk). "
                    "You can force it by enabling it in the `Config` tab"
                ),
            )

    uploaded_file = st.file_uploader("Upload your file", accept_multiple_files=False, type=list(DocumentTypes))

    st.sidebar.header("Processing status")

    if not uploaded_file:
        st.sidebar.badge("Pending file upload", color="gray")

    else:
        parsed_document, chunked_document = process_file(uploaded_file, enable_augmented_metadata)

        st.subheader("Explore the parsing and chunking results")
        parsing_tab, chunking_tab = st.tabs(["Parsing", "Chunking"])

        with parsing_tab:
            _display_parsed_document(parsed_document)

        with chunking_tab:
            _display_chunk(chunked_document)

    st.sidebar.header("Processed files")
    files = app_state._get_document_names_from_app_state()
    if files is None:
        st.sidebar.badge("Pending file upload", color="gray")
    else:
        md_content = "\n".join(f"- :blue-badge[{file_name}]" for file_name in files)
        st.sidebar.markdown(md_content)


def process_file(
    uploaded_file: "UploadedFile", enable_augmented_metadata: bool
) -> "tuple[ParsedDocument, ChunkedDocument]":
    try:
        config = app_state._get_config_from_app_state()
    except Exception:
        st.error("Error loading config")
        st.stop()

    with st.spinner("Parsing...", show_time=True):
        try:
            parsed_document = rag_pipeline.parse_file(config, uploaded_file)
        except Exception:
            error_handling._handle_error("Parsing failed")
    if not parsed_document.content:
        error_handling._handle_error("Parsing failed: extracted no content from the given file")
    else:
        st.toast("Parsing successful")

    with st.spinner("Chunking..."):
        try:
            chunked_document = rag_pipeline.chunk_document(
                config, parsed_document, enable_augmented_metadata=enable_augmented_metadata
            )
        except Exception:
            error_handling._handle_error("Chunking failed")
    if not chunked_document:
        error_handling._handle_error("Chunking failed: got no chunks from the parsed document content")
    else:
        st.toast("Chunking successful")

    with st.spinner("Adding..."):
        try:
            VectorStore(config=config.vector_search).add(chunked_document)
        except Exception:
            error_handling._handle_error("Insertion into the vector store failed.")

    app_state._add_document_name_to_app_state(uploaded_file.name)
    st.toast("Insertion successful")
    st.sidebar.success("File processing successful")

    return parsed_document, chunked_document


def _display_parsed_document(parsed_document: "ParsedDocument"):
    with st.expander("Metadata", expanded=True):
        metadata_as_dict = parsed_document.metadata.model_dump(exclude={"pos_to_page_map", "pos_to_section_map"})
        st.json(metadata_as_dict)

    with st.expander("Table of Contents", expanded=False):
        st.json(parsed_document.toc.model_dump()["entries"])

    with st.expander("Position to page mapping", expanded=False):
        pos_to_page_map = parsed_document.metadata.pos_to_page_map
        formatted_pos_to_page_map = {str(key): value for key, value in pos_to_page_map.items()}
        st.code("# (start_position, end_position): page_number")
        st.json(formatted_pos_to_page_map)

    with st.expander("Position to section mapping", expanded=False):
        pos_to_section_map = parsed_document.metadata.pos_to_section_map
        formatted_pos_to_section_map = {str(key): value for key, value in pos_to_section_map.items()}
        st.code("# (start_position, end_position): [section_level, section_title]")
        st.json(formatted_pos_to_section_map)


@st.fragment
def _display_chunk(chunked_document: "ChunkedDocument"):
    max_chunk_idx = len(chunked_document) - 1
    default = random.randint(0, max_chunk_idx)
    chunk_idx = st.number_input("Select chunk index", min_value=0, max_value=max_chunk_idx, value=default)
    chunk = chunked_document[chunk_idx]

    with st.expander("chunk.id", expanded=True):
        st.code(chunk.id)

    with st.expander("chunk.text", expanded=False):
        st.markdown(chunk.text)

    with st.expander("chunk.metadata", expanded=False):
        st.json(chunk.metadata.model_dump())


main()
