import sys

import streamlit as st

from utils.app_state import _add_config_to_app_state


def main():
    st.set_page_config(page_title="Context Retriever - Welcome")

    st.title("Welcome to the Context retriever!")

    st.markdown(
        """
        This app allows you to retrieve the most relevant parts (chunks) of a document according 
        to a given question (query).

        Note that
        - By "relevance", we mean semantic similarity.
        - You won't get an answer to your question based on the document data, but the pieces of 
        the document that contain information related to your question.

        ## How to use it
        Using it is very simple
        1. Go to the "**Add documents**" tab, and upload a PDF file. Once the process completes 
        you'll be able to explore the metadata generated while processing.
        2. Go to the "**Retrieve chunks**" tab, type your query, and hit the "Search"  button.

        In addition, you can go to the **Config** tab to check and update the current configuration.
    """
    )

    try:
        _add_config_to_app_state(is_original=True)
    except Exception:
        st.error("Error setting app config")
        sys.exit(1)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)
    main()
