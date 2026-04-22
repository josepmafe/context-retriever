from typing import TYPE_CHECKING

import streamlit as st

from utils.rag_pipeline import get_config

if TYPE_CHECKING:
    from context_retriever.rag.config import RAGConfig

CONFIG_KEY = "config"
ORIGINAL_CONFIG_KEY = "original_config"
STATUS_KEY = "document_name"


def _add_config_to_app_state(config: "RAGConfig | None" = None, *, is_original: bool = False):
    if config is None:
        config = get_config()

    st.session_state[CONFIG_KEY] = config

    if is_original:
        st.session_state[ORIGINAL_CONFIG_KEY] = config


def _add_document_name_to_app_state(document_name: str):
    document_names = _get_document_names_from_app_state()
    if document_names is None:
        document_names = [document_name]
    else:
        if document_name not in document_names:
            document_names.append(document_name)
    st.session_state[STATUS_KEY] = document_names


def _get_config_from_app_state(is_original: bool = False) -> "RAGConfig | None":
    config_key = ORIGINAL_CONFIG_KEY if is_original else CONFIG_KEY
    return st.session_state.get(config_key)


def _get_document_names_from_app_state() -> list[str] | None:
    return st.session_state.get(STATUS_KEY)
