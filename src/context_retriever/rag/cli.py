"""Command-line interface for the context retriever RAG pipeline.

Provides an interactive CLI that walks the user through selecting a document,
entering a query, and optionally enabling multi-query generation and re-ranking
before displaying the retrieved chunks.
"""

import logging
import pathlib
import textwrap
from typing import TYPE_CHECKING

from context_retriever.rag import RAGConfig
from context_retriever.rag.parsing import DocumentTypes
from context_retriever.rag.pipeline import add_to_vector_store, retrieve_from_vector_store

if TYPE_CHECKING:
    from context_retriever.rag.vector_search.model import RetrievedDocuments


logger = logging.getLogger(__name__)


_FORMATTABLE_CHUNK_OUTPUT = """\
Chunk ID: {chunk_id!r}

Chunk text
```markdown
{chunk_text}
```

Chunk metadata
```json
{chunk_metadata}
```
"""


def main(
    file_name: str | None = None,
    query: str | None = None,
    *,
    enable_multi_query: bool = False,
    enable_reranking: bool = False,
):
    """Run the interactive RAG pipeline.

    When called with no arguments the user is prompted interactively for the
    document path, the search query, and whether to enable multi-query
    generation and re-ranking.  All prompts can be bypassed by passing the
    corresponding arguments directly (e.g. when invoking from a script).

    Args:
        file_name: Path to the input document.  The user is prompted if omitted
            or if the path is invalid.
        query: The search query.  The user is prompted if omitted or empty.
        enable_multi_query: Generate alternative queries to improve recall.
        enable_reranking: Re-rank the initially retrieved chunks before returning.
    """
    # if file name is None, assume the user did not set any arguments when invoking the app
    ask_for_bool_flags = file_name is None

    if file_name is None or not _is_file_valid(file_name):
        file_name = _ask_for_file()

    file_path = pathlib.Path(file_name)
    logger.debug("Using %r", file_name)

    if not query:
        query = _ask_for_query()

    if ask_for_bool_flags and not enable_multi_query:
        enable_multi_query = _ask_for_bool_flag("Enable multi-query generation?")

    if ask_for_bool_flags and not enable_reranking:
        enable_reranking = _ask_for_bool_flag("Enable re-ranking?")

    config = RAGConfig()
    add_to_vector_store(config=config, file_path=file_path)
    retrieved_chunks = retrieve_from_vector_store(
        config=config,
        query=query,
        where={"file_name": file_path.name},
        enable_multi_query=enable_multi_query,
        enable_reranking=enable_reranking,
    )
    _display_retrieved_chunks(retrieved_chunks)


def _ask_for_file(max_tries: int = 10) -> str:
    """Prompt the user until a valid file path is entered.

    Raises:
        RuntimeError: If the user has not provided a valid path after *max_tries* attempts.
    """
    n_tries = 0
    while True:
        n_tries += 1
        if n_tries == max_tries:
            raise RuntimeError(f"Maximum number of retries ({max_tries}) exceeded while asking for a valid file path")

        file_name = input("Provide the input file: ")
        if _is_file_valid(file_name):
            return file_name


def _is_file_valid(file_name: str) -> bool:
    """Return True if *file_name* exists on disk and has a supported extension."""
    file_path = pathlib.Path(file_name)

    if (file_type := file_path.suffix.strip(".")) not in DocumentTypes:
        accepted_types = list(item.value for item in DocumentTypes)
        logger.warning("Invalid file type %r. Accepted file types are %s", file_type, accepted_types)
        return False

    if not file_path.exists():
        logger.warning("Invalid file: %r does not exist", file_name)
        return False

    return True


def _ask_for_query(max_tries: int = 10) -> str:
    """Prompt the user until a non-empty query is entered.

    Raises:
        RuntimeError: If the user has not provided a valid query after *max_tries* attempts.
    """
    n_tries = 0
    while True:
        n_tries += 1
        if n_tries == max_tries:
            raise RuntimeError(f"Maximum number of retries ({max_tries}) exceeded while asking for a valid query")

        query = input("Provide the searching query: ")
        if _is_query_valid(query):
            return query


def _is_query_valid(query: str) -> bool:
    """Return True if *query* is a non-empty string."""
    if not query:
        logger.warning("Invalid query: provide a non-empty query")
        return False

    return True


def _ask_for_bool_flag(msg: str) -> bool:
    """Prompt the user for a yes/no answer. Returns True only for the exact string ``'yes'``."""
    raw_value = input(f"{msg} yes/[no] ")
    return raw_value.lower() == "yes"


def _display_retrieved_chunks(retrieved_chunks: "RetrievedDocuments"):
    """Print the retrieved chunks to stdout in a human-readable format."""
    result_parts = ["\nRetrieved Chunks"]
    for chunk in retrieved_chunks:
        result_parts.append("=" * 120)
        result_parts.append(
            _FORMATTABLE_CHUNK_OUTPUT.format(
                chunk_id=chunk.id,
                chunk_text=textwrap.fill(chunk.text, width=120).strip().strip("\n"),
                chunk_metadata=chunk.metadata.model_dump_json(indent=4),
            )
        )

    print("\n".join(result_parts), flush=True)
