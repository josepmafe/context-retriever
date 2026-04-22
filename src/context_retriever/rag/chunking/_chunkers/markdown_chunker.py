import logging
from typing import TYPE_CHECKING

from langchain_text_splitters import MarkdownTextSplitter

from .base_chunker import BaseDocumentChunker
from ..model import Chunk, ChunkedDocument, ChunkMetadata


if TYPE_CHECKING:
    from ..config import ChunkingConfig
    from ...parsing.model import ParsedDocument


logger = logging.getLogger(__name__)


class MarkdownChunker(BaseDocumentChunker):
    """Chunker for Markdown-formatted documents.

    Uses :class:`~langchain_text_splitters.MarkdownTextSplitter` to split the
    document on Markdown structure boundaries, then records the character-level
    position of each chunk so that page numbers and section headings can be
    attached to the chunk metadata.

    Optionally generates an LLM-produced summary for each chunk when
    ``enable_augmented_metadata`` is ``True`` (either via the config or the
    keyword argument to :meth:`chunk_document`).
    """

    def __init__(self, config: "ChunkingConfig"):
        super().__init__(config)
        self.splitter = MarkdownTextSplitter(chunk_size=self.config.chunk_size, chunk_overlap=self.config.chunk_overlap)

    @property
    def format(self) -> str:
        return "markdown"

    def chunk_document(
        self, document: "ParsedDocument", *, enable_augmented_metadata: bool = False
    ) -> "ChunkedDocument":
        """Split *document* into chunks and return the resulting :data:`~context_retriever.rag.chunking.model.ChunkedDocument`.

        Args:
            document: The parsed document to chunk.  Must be in ``'markdown'`` format.
            enable_augmented_metadata: When ``True``, generate an LLM summary for
                each chunk.  Overridden to ``True`` if
                ``config.enable_augmented_metadata`` is set.
        """
        self._validate_document_format(document)
        enable_augmented_metadata = enable_augmented_metadata or self.config.enable_augmented_metadata

        text = document.content
        raw_chunks = self.splitter.split_text(text)
        n_chunks = len(raw_chunks)

        chunks, last_known_chunk_start_position = [], 0
        for idx, raw_chunk in enumerate(raw_chunks, start=1):
            chunk_start_position = text.find(raw_chunk, last_known_chunk_start_position)
            if chunk_start_position == -1:
                logger.warning(
                    "Could not locate chunk %d/%d in the original document text (search started at position %d). "
                    "Page and section metadata for this chunk will be unavailable.",
                    idx,
                    n_chunks,
                    last_known_chunk_start_position,
                )
            chunk_end_position = chunk_start_position + len(raw_chunk)
            chunk_metadata_raw_input = {
                "idx": idx,
                "n_chunks": n_chunks,
                "chunk_start_position": chunk_start_position,
                "chunk_end_position": chunk_end_position,
                "format": self.format,
                "document": document,
            }
            if enable_augmented_metadata:
                chunk_metadata_raw_input["summary"] = self.augmented_metadata_generator.write_chunk_summary(raw_chunk)
                chunk_metadata_raw_input["topics"] = self.augmented_metadata_generator.infer_chunk_topics(raw_chunk)

            chunk_metadata = ChunkMetadata.from_raw_input(**chunk_metadata_raw_input)
            chunk = Chunk.from_raw_input(idx=idx, raw_chunk=raw_chunk, chunk_metadata=chunk_metadata)
            chunks.append(chunk)
            # TODO: advancing by 1 is sufficient to avoid re-matching the same position, but with
            # chunk_overlap > 0 the overlapping tail of one chunk is also the head of the next.
            # If a repeated phrase appears at the overlap boundary, find() may resolve to the wrong
            # occurrence.  A safer approach would track the expected next chunk start from the
            # splitter itself rather than re-deriving it via find().
            last_known_chunk_start_position = chunk_start_position + 1

        return chunks
