import abc
from typing import TYPE_CHECKING

from ..augmented_metadata_generator import AugmentedMetadataGenerator

if TYPE_CHECKING:
    from ..config import ChunkingConfig
    from ..model import ChunkedDocument
    from ...parsing.model import ParsedDocument


class BaseDocumentChunker(abc.ABC):
    """Abstract base class for all document chunkers.

    Subclasses must declare the :attr:`format` they handle and implement
    :meth:`chunk_document` to split a
    :class:`~context_retriever.rag.parsing.model.ParsedDocument` into a
    :data:`~context_retriever.rag.chunking.model.ChunkedDocument`.
    """

    def __init__(self, config: "ChunkingConfig"):
        self.config = config
        self._augmented_metadata_generator: "AugmentedMetadataGenerator | None" = None

    @property
    @abc.abstractmethod
    def format(self) -> str:
        """The format that this chunker is designed to handle."""
        ...

    @abc.abstractmethod
    def chunk_document(self, document: "ParsedDocument") -> "ChunkedDocument":
        """Chunk the input document into smaller pieces."""
        ...

    @property
    def augmented_metadata_generator(self) -> "AugmentedMetadataGenerator":
        """Lazily initialize the metadata generator to avoid looking up the API key when the feature is disabled."""
        if self._augmented_metadata_generator is None:
            self._augmented_metadata_generator = AugmentedMetadataGenerator(
                model_name=self.config.augmented_metadata.model_name,
                model_provider=self.config.augmented_metadata.model_provider,
                api_key=self.config.augmented_metadata.provider_api_key,
                max_retries=self.config.augmented_metadata.max_retries,
            )
        return self._augmented_metadata_generator

    def _validate_document_format(self, document: "ParsedDocument"):
        """Validate that the input document is in the correct format for this chunker."""
        if document.metadata.format != self.format:
            raise ValueError(
                f"Document format {document.metadata.format!r} does not match chunker format {self.format!r}"
            )
