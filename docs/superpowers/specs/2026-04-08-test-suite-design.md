# Test Suite Design — context_retriever RAG Pipeline

**Date:** 2026-04-08
**Scope:** RAG pipeline only (`parsing`, `chunking`, `vector_search`). UI/CLI excluded.
**Approach:** Option B — real-where-possible unit tests + end-to-end integration tests.

---

## Approach Summary

- **Unit tests** use real implementations for pure logic (config, models, deterministic parser, markdown chunker, factories). Only LLM calls and Cohere API calls are mocked.
- **Integration tests** use real API calls (OpenAI embeddings, Cohere reranking) and a real ChromaDB instance. Tests requiring `OPENAI_API_KEY` skip automatically when it is not set; tests requiring `COHERE_API_KEY` skip automatically when it is not set.
- **Existing tests** (20 tests in `tests/`) are migrated into the new structure.

---

## Folder Structure

```
tests/
├── conftest.py                         # Root: shared fixtures (PDF path, sample markdown)
├── fixtures/
│   └── sample.pdf                      # Small 2-3 page real PDF checked into the repo
│
├── unit/
│   ├── conftest.py                     # Unit-level fixtures (mock factories, mock LLM)
│   ├── parsing/
│   │   ├── test_config.py
│   │   ├── test_models.py
│   │   ├── test_document_parser.py
│   │   ├── test_deterministic_parser.py
│   │   └── test_llm_parser.py
│   ├── chunking/
│   │   ├── test_config.py
│   │   ├── test_models.py
│   │   ├── test_document_chunker.py
│   │   └── test_markdown_chunker.py
│   └── vector_search/
│       ├── test_config.py
│       ├── test_models.py
│       ├── test_vector_store.py
│       └── test_rerankers.py
│
└── integration/
    ├── conftest.py                     # API key guards, cleanup, real PDF fixture
    ├── parsing/
    │   └── test_pdf_parsing.py
    ├── chunking/
    │   └── test_chunking_pipeline.py
    ├── vector_search/
    │   └── test_vector_store.py
    └── pipeline/
        └── test_full_pipeline.py
```

---

## Pytest Configuration Changes

Add to `pyproject.toml`:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "integration: marks tests as integration tests (require API keys)",
]
```

Run unit tests only: `pytest tests/unit/`
Run all tests: `pytest`
Run excluding integration: `pytest -m "not integration"`

---

## Fixtures

### `tests/fixtures/sample.pdf`
A small 2-3 page PDF with headings and body text, checked into the repo. Used by both unit tests (deterministic parser) and integration tests (full pipeline). No copyrighted content.

### Root `conftest.py`
- `sample_pdf_path` — absolute path to `tests/fixtures/sample.pdf`
- `sample_markdown` — a short multi-heading markdown string for chunking unit tests

### Integration `conftest.py`
- `openai_api_key_required` — session-scoped fixture that calls `pytest.skip()` if `OPENAI_API_KEY` is not set; applied via `autouse` on any test class or module that needs it
- `cohere_api_key_required` — session-scoped fixture that calls `pytest.skip()` if `COHERE_API_KEY` is not set; applied via `autouse` on any test class or module that needs it
- `tmp_chroma_collection` — creates a unique collection name per test run, yields it, deletes after test

Each integration test file declares which key it needs at the top of the module using `pytestmark`:
```python
# example for a Cohere-only test module
pytestmark = pytest.mark.usefixtures("cohere_api_key_required")
```
Tests that need both keys declare both fixtures.

---

## Unit Test Coverage

### `unit/parsing/test_config.py`
- `ParsingConfig` defaults: `parser_type="deterministic"`, `include_images=False`, `include_headers=True`, `include_footers=False`
- Env var override: `RAG__PARSING__PARSER_TYPE` changes parser type
- Unknown parser type raises `ValidationError`

### `unit/parsing/test_models.py`
- `ParsedDocument` construction with required and optional fields
- `DocumentMetadata` with empty maps
- `TableOfContentsEntry` and `DocumentTableOfContents` serialization

### `unit/parsing/test_document_parser.py`
- `DocumentParser.parse()` delegates to the parser returned by factory (mocked factory)
- Second call with same path returns cached result (no second factory call)
- Factory receives the correct `ParsingConfig`
- Factory called with `parser_type="llm"` returns an `LLMBasedPDFParser` instance

### `unit/parsing/test_deterministic_parser.py` *(migrated from `test_deterministic_parser.py`)*
- **Migrated (I-3):** `test_section_map_repeated_heading_maps_to_correct_position`
- **Migrated (I-3):** `test_section_map_repeated_heading_second_entry_has_correct_start`
- **Migrated (I-8):** `test_page_map_last_char_of_last_page_is_attributed`
- **Migrated (I-8):** `test_page_map_covers_all_page_content_positions`
- **New:** single-page document produces page map with one entry
- **New:** document with no headings produces empty section map
- **New:** TOC is extracted when present in PDF
- **New:** `parse()` returns a `ParsedDocument` with non-empty `content` for `sample.pdf`

### `unit/parsing/test_llm_parser.py`
- `LLMBasedPDFParser.parse()` calls the LLM with the PDF content (mocked LLM)
- Mocked LLM response is correctly mapped to `ParsedDocument`
- LLM API error propagates as a raised exception (not silently swallowed)

### `unit/chunking/test_config.py`
- `ChunkingConfig` defaults: `chunker_type="markdown"`, `chunk_size=1000`, `chunk_overlap=200`, `augment_metadata=False`
- `chunk_overlap` must be less than `chunk_size` (`ValidationError` otherwise)
- Env var override: `RAG__CHUNKING__CHUNK_SIZE` changes chunk size

### `unit/chunking/test_models.py`
- `Chunk` construction, auto-generated id
- `ChunkMetadata` computed field `char_count` equals `len(text)`
- `ChunkMetadata` computed field `file_type` derived from file path extension
- `ChunkedDocument` contains correct number of chunks

### `unit/chunking/test_document_chunker.py`
- `DocumentChunker.chunk()` delegates to chunker returned by factory (mocked)
- Factory receives the correct `ChunkingConfig`

### `unit/chunking/test_markdown_chunker.py`
- Markdown with 3 H2 headings produces at least 3 chunks
- Chunk size is respected (no chunk exceeds `chunk_size` tokens by significant margin)
- Each chunk's `metadata.section_heading` matches the nearest heading above it
- Each chunk's `metadata.page_number` is set when `ParsedDocument` provides page mapping
- Overlap: consecutive chunks share some text when `chunk_overlap > 0`

### `unit/vector_search/test_config.py` *(migrated from `test_vector_search_config.py`)*
- **Migrated:** all 14 existing tests for `MultiQueryConfig`, `RerankingConfig`, `VectorSearchConfig`
- **New:** invalid embedding provider raises `ValidationError`
- **New:** `effective_top_k` equals `top_k` when reranking is disabled
- **New:** `effective_top_k` equals `reranking.top_k` when reranking is enabled
- **New:** `RerankingConfig` with `reranker_type="cohere"` requires `COHERE_API_KEY`
- **New:** `RerankingConfig` with `reranker_type="llm"` requires an LLM provider API key

### `unit/vector_search/test_models.py`
- `Document` construction with id, text, metadata
- `DocumentMetadata` optional fields default to `None`
- `RetrievedDocuments` contains list of Documents with scores

### `unit/vector_search/test_vector_store.py`
- `add()` calls ChromaDB collection's `add()` with correct ids/documents/metadatas (mocked embedding function)
- `query()` returns correct number of results (`top_k`)
- `delete()` removes document by id; subsequent query does not return it
- Empty collection query returns empty results

### `unit/vector_search/test_rerankers.py`
- `CohereReranker.rerank()` returns documents sorted by Cohere score (mocked Cohere client)
- `CohereReranker.rerank()` returns at most `top_k` results
- `LLMReranker.rerank()` parses LLM ranking response and reorders correctly (mocked LLM)
- `LLMReranker.rerank()` returns at most `top_k` results
- `get_reranker()` factory returns `CohereReranker` for `reranker_type="cohere"`
- `get_reranker()` factory returns `LLMReranker` for `reranker_type="llm"`
- Unknown `reranker_type` raises a clear error

---

## Integration Test Coverage

### `integration/parsing/test_pdf_parsing.py`
*Requires: `OPENAI_API_KEY` is not needed; no API calls for deterministic parser. LLM parser tests require `OPENAI_API_KEY`.*

**DeterministicPDFParser** (no key required):
- Parse `sample.pdf`; result has non-empty `content`
- `metadata.page_count` matches actual page count of the PDF
- If PDF has headings, `toc` is non-empty

**LLMBasedPDFParser** (requires `OPENAI_API_KEY`):
- Parse `sample.pdf` with LLM parser; result has non-empty `content`
- Result structure matches `ParsedDocument` schema

### `integration/chunking/test_chunking_pipeline.py`
*Requires: no API keys (deterministic parser + markdown chunker only).*

- Parse `sample.pdf` then chunk with `MarkdownChunker`; produces at least 1 chunk
- Every chunk has `metadata.page_number` set (not None)
- Every chunk has `metadata.section_heading` set when PDF has headings
- Augmented metadata generation (summaries/topics via LLM) skipped unless `OPENAI_API_KEY` is set

### `integration/vector_search/test_vector_store.py`
*Requires: `OPENAI_API_KEY` for OpenAI embedding tests; `COHERE_API_KEY` for Cohere embedding tests.*

**OpenAI embeddings** (requires `OPENAI_API_KEY`):
- Add 5 `Document` objects with real OpenAI embeddings; query returns top-3
- Query with a phrase from one of the documents returns that document in top result
- Delete a document by id; re-query confirms it is gone
- Multi-query: enable `MultiQueryConfig`, verify more candidates are retrieved

**Cohere embeddings** (requires `COHERE_API_KEY`):
- Add 5 `Document` objects with real Cohere embeddings; query returns top-3
- Query with a phrase from one of the documents returns that document in top result

**CohereReranker** (requires `COHERE_API_KEY`):
- Rerank a list of 5 documents against a query; scores are in descending order
- Returns at most `top_k` results

**LLMReranker** (requires `OPENAI_API_KEY`):
- Rerank a list of 5 documents against a query; returned order differs from input order
- Returns at most `top_k` results

### `integration/pipeline/test_full_pipeline.py`
*Requires: `OPENAI_API_KEY`. Cohere reranking variant also requires `COHERE_API_KEY`.*

- `add_to_vector_store(sample.pdf, config)` completes without error
- `retrieve_from_vector_store(query, config)` returns chunks whose text contains content from the PDF
- With `CohereReranker` enabled, results differ from unranked order (requires `COHERE_API_KEY`, else skipped)
- With `LLMReranker` enabled, results differ from unranked order (requires `OPENAI_API_KEY`)
- Teardown: delete the collection after each test

---

## Migration Map

| Old file | New location |
|---|---|
| `tests/test_deterministic_parser.py` | `tests/unit/parsing/test_deterministic_parser.py` |
| `tests/test_vector_search_config.py` | `tests/unit/vector_search/test_config.py` |

---

## Agent Parallelisation Plan

Three agents work in parallel after shared setup is done:

| Agent | Scope |
|---|---|
| Agent A | `unit/parsing/` + `integration/parsing/` |
| Agent B | `unit/chunking/` + `integration/chunking/` |
| Agent C | `unit/vector_search/` + `integration/vector_search/` + `integration/pipeline/` |

Shared setup (root `conftest.py`, `fixtures/sample.pdf`, `pyproject.toml` changes, `integration/conftest.py`) is done by the main session before agents are dispatched.
