import streamlit as st


def _handle_error(error_msg: str, sidebar_msg: str = "File processing failed"):
    st.error(error_msg)
    st.sidebar.warning(sidebar_msg)
    st.stop()
