from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base_chunker import BaseDocumentChunker
    from .. import ChunkingConfig


def get_chunker(config: "ChunkingConfig") -> "BaseDocumentChunker":
    """Get the chunker according to the given config."""

    if config.chunker_type == "markdown":
        from .markdown_chunker import MarkdownChunker

        return MarkdownChunker(config)

    else:
        raise ValueError(f"Unsupported parser type: {config.chunker_type!r}")
