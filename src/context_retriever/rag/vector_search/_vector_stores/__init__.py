from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base_vector_store import BaseVectorStore
    from ..config import VectorSearchConfig


def get_vector_store(config: "VectorSearchConfig") -> "BaseVectorStore":
    """Return the vector-store backend for the given *config*.

    Raises:
        ValueError: If ``config.vector_store_type`` is not a recognised backend.
    """
    if config.vector_store_type == "chromadb":
        from .chromadb_vector_store import ChromaDBVectorStore

        return ChromaDBVectorStore(config)

    else:
        raise ValueError(f"Unsupported vector store type: {config.vector_store_type}")
