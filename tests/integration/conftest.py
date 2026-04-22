"""Integration-level fixtures: API key guards, ChromaDB cleanup, real PDF path."""

import os
import uuid

import dotenv
import pytest

import chromadb


@pytest.fixture(scope="session", autouse=True)
def load_env():
    dotenv.load_dotenv()


@pytest.fixture(scope="session")
def openai_api_key_required():
    """Skip the entire session/module if OPENAI_API_KEY is not set."""
    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set — skipping integration test")


@pytest.fixture(scope="session")
def cohere_api_key_required():
    """Skip the entire session/module if COHERE_API_KEY is not set."""
    if not os.getenv("COHERE_API_KEY"):
        pytest.skip("COHERE_API_KEY not set — skipping integration test")


@pytest.fixture
def tmp_chroma_collection():
    """
    Yield a unique ChromaDB collection name per test run.
    The collection is deleted after the test to avoid leftover state.
    """
    client = chromadb.Client()
    collection_name = f"test_{uuid.uuid4().hex[:12]}"
    yield collection_name
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
