from typing import TYPE_CHECKING

from ._chunkers import get_chunker
from .._shared.observability import log_time

if TYPE_CHECKING:
    from .config import ChunkingConfig
    from ._chunkers.base_chunker import BaseDocumentChunker
    from .model import ChunkedDocument
    from ..parsing.model import ParsedDocument


class DocumentChunker:
    """High-level document chunker that delegates to the appropriate format-specific chunker.

    The underlying chunker is created lazily on first use and reused for
    subsequent calls, so repeated chunking of documents with the same config
    avoids redundant initialisation.
    """

    def __init__(self, config: "ChunkingConfig"):
        self.config = config
        self._chunker: "BaseDocumentChunker | None" = None

    @log_time(msg="Chunked document (and generated chunk(s) metadata)")
    def chunk_document(self, parsed_document: "ParsedDocument", **kwargs) -> "ChunkedDocument":
        if not parsed_document.content:
            raise ValueError("Cannot chunk an empty document")

        chunker = self._get_chunker()
        return chunker.chunk_document(parsed_document, **kwargs)

    def _get_chunker(self) -> "BaseDocumentChunker":
        """Return the chunker instance, creating it on the first call."""
        if self._chunker is None:
            self._chunker = get_chunker(self.config)
        return self._chunker
