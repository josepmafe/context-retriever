import collections
import logging
from typing import TYPE_CHECKING, override

import chromadb
import chromadb.errors
import numpy as np
from chromadb.utils import embedding_functions

from .base_vector_store import BaseVectorStore
from ..model import Document
from ..._shared.observability import log_usage, log_time

if TYPE_CHECKING:
    from chromadb.api.models.Collection import Collection
    from chromadb.api.types import Documents, Embeddable, EmbeddingFunction, Embeddings, Where
    from cohere import EmbedResponse
    from openai.types.create_embedding_response import CreateEmbeddingResponse

    from ..config import VectorSearchConfig
    from ..model import RetrievedDocuments
    from ...chunking.model import ChunkedDocument, ChunkMetadata


logger = logging.getLogger(__name__)


class CustomOpenAIEmbeddingFunction(embedding_functions.OpenAIEmbeddingFunction):
    """OpenAI embedding function with usage tracking and configurable retries.

    Extends the base class to log API usage via :func:`~log_usage` and expose a
    ``max_retries`` parameter (total attempts) forwarded to the OpenAI SDK client.
    """

    def __init__(self, api_key: str, model_name: str, dimensions: int | None = None, max_retries: int = 3):
        try:
            import openai
        except ImportError:
            raise ValueError("The openai python package is not installed. Please install it with `pip install openai`")

        self.model_name = model_name
        self.api_key = api_key
        self.dimensions = dimensions
        # max_retries is total attempts; OpenAI SDK expects number of retries (attempts - 1)
        self.max_retries = max(0, max_retries - 1)
        self.client = openai.OpenAI(api_key=api_key, max_retries=self.max_retries)

        # parent OpenAI function expects it, even if we don't use it
        self.api_key_env_var = ""
        self.organization_id = None
        self.api_base = None
        self.api_type = None
        self.api_version = None
        self.deployment_id = None
        self.default_headers = None

    @override
    def __call__(self, input: "Documents") -> "Embeddings":
        """
        Generate embeddings for the given documents.

        Args:
            input: Documents to generate embeddings for.
        Returns:
            Embeddings for the documents.
        """
        if not input:
            return []

        embedding_params = {
            "model": self.model_name,
            "input": input,
        }
        if self.dimensions is not None and "text-embedding-3" in self.model_name:
            embedding_params["dimensions"] = self.dimensions

        response = self._create_openai_embeddings(**embedding_params)
        return [np.array(data.embedding, dtype=np.float32) for data in response.data]

    @log_usage
    def _create_openai_embeddings(self, **embedding_params) -> "CreateEmbeddingResponse":
        return self.client.embeddings.create(**embedding_params)


class CustomCohereEmbeddingFunction(embedding_functions.CohereEmbeddingFunction):
    """Cohere embedding function with usage tracking and configurable retries.

    Extends the base class to drop the ``pillow`` dependency, restrict inputs to
    text-only, log API usage via :func:`~log_usage`, and expose a ``max_retries``
    parameter (total attempts) passed through to the Cohere SDK.
    """

    def __init__(self, api_key: str, model_name: str, max_retries: int = 3):
        try:
            import cohere
        except ImportError:
            raise ValueError("The cohere python package is not installed. Please install it with `pip install cohere`")

        self.model_name = model_name
        self.api_key = api_key
        # max_retries is total attempts; Cohere SDK expects number of retries (attempts - 1)
        self.max_retries = max(0, max_retries - 1)
        self.client = cohere.Client(self.api_key)

        self.api_key_env_var = ""  # parent Cohere expects it, even if we don't use it
        

    @override
    def __call__(self, input: "Documents") -> "Embeddings":  # type: ignore
        """
        Generate embeddings for the given documents.

        Note that we consider only text embeddings, even if cohere also accepts images.

        Args:
            input: Documents to generate embeddings for.
        Returns:
            Embeddings for the documents.
        """
        if not input:
            return []

        response = self._create_cohere_embeddings(input)
        return [np.array(embeddings, dtype=np.float32) for embeddings in response.embeddings]

    @log_usage
    def _create_cohere_embeddings(self, input: "Documents") -> "EmbedResponse":
        return self.client.embed(
            texts=input,
            model=self.model_name,
            input_type="search_document",
            request_options={"max_retries": self.max_retries},
        )


class ChromaDBVectorStore(BaseVectorStore):
    """ChromaDB-backed vector store.

    Uses an in-memory :class:`chromadb.Client` and gets-or-creates a collection
    named ``config.collection_name``.  Documents are embedded using the function
    selected by ``config.embedding_model_provider``.

    Multi-query expansion and re-ranking are both opt-in via the ``search``
    keyword arguments or the corresponding ``config`` flags.
    """

    def __init__(self, config: "VectorSearchConfig"):
        super().__init__(config)
        self.client = chromadb.Client()
        self._collection: "Collection | None" = None  # lazy initialization

    @property
    def collection(self) -> "Collection":
        """The ChromaDB collection used to store the documents. Lazy-initialized."""
        if self._collection is None:
            self._collection = self._get_or_create_collection()
        return self._collection

    def add(self, chunked_document: "ChunkedDocument"):
        """Add the given chunked document to the ChromaDB collection.

        Uses upsert so that re-uploading the same document overwrites existing
        chunks rather than raising an error due to a duplicated ID.
        """
        collection = self.collection  # ensure the collection is initialized
        logger.info("Adding %d document chunks(s) to the collection", len(chunked_document))
        collection.upsert(
            documents=[chunk.text for chunk in chunked_document],
            metadatas=[self._format_chunk_metadata(chunk.metadata) for chunk in chunked_document],
            ids=[chunk.id for chunk in chunked_document],
        )

        logger.info("Successfully added %d document(s) to the collection", collection.count())

    def search(
        self,
        query: str,
        where: "Where | None" = None,
        *,
        enable_multi_query: bool = False,
        enable_reranking: bool = False,
    ) -> "RetrievedDocuments":
        if where is not None:
            logger.info("Searching documents according to the following filter criteria: %s", where)

        queries = [query]
        if enable_multi_query or self.config.enable_multi_query:
            alternative_queries = self._generate_alternative_queries(query)
            queries += alternative_queries

        retrieved_docs = self._search_docs_for_queries(queries, where=where)
        if enable_reranking or self.config.enable_reranking:
            retrieved_docs = self._rerank_retrieved_docs(query, retrieved_docs)

        return retrieved_docs[: self.config.top_k]

    @staticmethod
    def _format_chunk_metadata(chunk_metadata: "ChunkMetadata") -> dict:
        """Format the chunk metadata to be stored in the vector store."""
        # chromadb does not accept None values in the metadata
        metadata_dict = chunk_metadata.model_dump(exclude_none=True)

        # chromadb does not accept list values in the metadata either
        raw_page_numbers = metadata_dict.pop("page_numbers", [])
        metadata_dict["page_numbers"] = ", ".join(str(num) for num in raw_page_numbers)
        raw_section_headings = metadata_dict.pop("section_headings", [])
        metadata_dict["section_headings"] = "\n".join(f"h{level}: {heading}" for level, heading in raw_section_headings)

        return metadata_dict

    @log_time(msg="Queried collection")
    def _search_docs_for_queries(self, queries: list[str], where: "Where | None" = None) -> "RetrievedDocuments":
        result = self.collection.query(query_texts=queries, n_results=self.config.effective_top_k, where=where)

        retrieved_docs = []
        for docs_info in zip(result["ids"], result["documents"], result["metadatas"]):
            for id, doc, metadata in zip(*docs_info):
                doc = Document.from_raw_input(id, doc, metadata)
                retrieved_docs.append(doc)

        doc_id_counts = collections.Counter(doc.id for doc in retrieved_docs)
        logger.info(
            "Retrieved %d doc(s) from the vector store using %d query(ies)",
            len(doc_id_counts),
            len(queries),
        )
        return sorted(set(retrieved_docs), key=lambda doc: doc_id_counts[doc.id], reverse=True)

    def _get_or_create_collection(self) -> "Collection":
        """Get the ChromaDB collection, or create it if it doesn't exist."""
        embedding_fn = self._get_embedding_function()

        try:
            collection = self.client.get_collection(name=self.config.collection_name, embedding_function=embedding_fn)
            logger.info(f"Using pre-existing ChromaDB collection {self.config.collection_name!r}")
        except chromadb.errors.NotFoundError:
            logger.info(f"Creating ChromaDB collection {self.config.collection_name!r}")
            collection = self.client.create_collection(
                name=self.config.collection_name, embedding_function=embedding_fn
            )
        return collection

    def _get_embedding_function(self) -> "EmbeddingFunction[Embeddable]":
        """Get the embedding function based on the configuration."""
        if self.config.embedding_model_provider == "openai":
            embedding_func = CustomOpenAIEmbeddingFunction
        elif self.config.embedding_model_provider == "cohere":
            embedding_func = CustomCohereEmbeddingFunction
        else:
            raise ValueError(f"Unsupported embedding model provider: {self.config.embedding_model_provider}")

        return embedding_func(
            api_key=self.config.embedding_provider_api_key.get_secret_value(),
            model_name=self.config.embedding_model_name,
            max_retries=self.config.embedding_max_retries,
        )  # type: ignore
