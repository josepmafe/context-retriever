# Vector Search Config Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract `MultiQueryConfig` and `RerankingConfig` from `VectorSearchConfig` into dedicated nested Pydantic-settings classes within `vector_search/config.py`.

**Architecture:** Two new `CommonConfig` subclasses with their own `env_prefix` values are defined in `vector_search/config.py` and nested inside `VectorSearchConfig` as `Field(default_factory=...)`. Flat `multi_query_*` and `reranking_*` fields on `VectorSearchConfig` are removed; downstream files update their field access paths.

**Tech Stack:** Python, pydantic-settings v2, pytest

---

## File Map

| File | Action |
|------|--------|
| `src/context_retriever/rag/vector_search/config.py` | Add `MultiQueryConfig`, `RerankingConfig`; rewrite `VectorSearchConfig` |
| `src/context_retriever/rag/vector_search/_vector_stores/base_vector_store.py` | Update multi-query field access paths |
| `src/context_retriever/rag/vector_search/_reranking/_rerankers/__init__.py` | Update reranking field access paths |
| `src/context_retriever/rag/vector_search/_reranking/_rerankers/llm_reranker.py` | Update reranking field access paths |
| `src/context_retriever/rag/vector_search/_reranking/_rerankers/cohere_reranker.py` | Update reranking field access paths |
| `.env.example` | Update multi-query and reranking env var names |
| `tests/test_vector_search_config.py` | Create — config unit tests |

---

### Task 1: Tests for `MultiQueryConfig`

**Files:**
- Create: `tests/test_vector_search_config.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_vector_search_config.py
import pytest
from pydantic import ValidationError

from context_retriever.rag.vector_search.config import MultiQueryConfig


def test_multi_query_config_defaults():
    config = MultiQueryConfig()
    assert config.model_provider == "openai"
    assert config.model_name == "gpt-5-nano"
    assert config.n_alternative_queries == 3


def test_multi_query_config_reads_env_vars(monkeypatch):
    monkeypatch.setenv("RAG__VECTOR_SEARCH__MULTI_QUERY__MODEL_NAME", "gpt-4o")
    monkeypatch.setenv("RAG__VECTOR_SEARCH__MULTI_QUERY__N_ALTERNATIVE_QUERIES", "5")
    config = MultiQueryConfig()
    assert config.model_name == "gpt-4o"
    assert config.n_alternative_queries == 5


def test_multi_query_config_provider_api_key_from_global(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = MultiQueryConfig()
    assert config.provider_api_key.get_secret_value() == "test-key"


def test_multi_query_config_provider_api_key_prefixed_override_takes_priority(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "global-key")
    monkeypatch.setenv("RAG__VECTOR_SEARCH__MULTI_QUERY__OPENAI_API_KEY", "override-key")
    config = MultiQueryConfig()
    assert config.provider_api_key.get_secret_value() == "override-key"


def test_multi_query_config_provider_api_key_raises_when_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RAG__VECTOR_SEARCH__MULTI_QUERY__OPENAI_API_KEY", raising=False)
    config = MultiQueryConfig()
    with pytest.raises(ValueError, match="API key for openai not found"):
        _ = config.provider_api_key
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_vector_search_config.py -v
```

Expected: `ImportError` — `MultiQueryConfig` does not exist yet.

---

### Task 2: Implement `MultiQueryConfig`

**Files:**
- Modify: `src/context_retriever/rag/vector_search/config.py`

- [ ] **Step 1: Add `MultiQueryConfig` before `VectorSearchConfig` in `config.py`**

The existing imports already include everything needed (`Field`, `SecretStr`, `computed_field`, `Literal`, `SettingsConfigDict`). Insert this class between the imports and `VectorSearchConfig`:

```python
class MultiQueryConfig(CommonConfig):
    """Configuration for multi-query retrieval."""

    model_config = SettingsConfigDict(env_prefix="rag__vector_search__multi_query__", env_file=".env", extra="ignore", frozen=True)

    model_provider: Literal["openai"] = Field(
        default="openai",
        description="The provider of the model used to generate the alternative queries.",
    )
    model_name: str = Field(
        default="gpt-5-nano",
        description="The name of the model used to generate the alternative queries.",
    )
    n_alternative_queries: int = Field(
        default=3,
        description="The number of alternative queries to generate from the original query.",
    )

    @computed_field
    @property
    def provider_api_key(self) -> SecretStr:
        """API key for the multi-query model provider."""
        return self._get_api_key_for_provider(self.model_provider)
```

- [ ] **Step 2: Run tests to verify they pass**

```bash
pytest tests/test_vector_search_config.py -v
```

Expected: all 5 tests PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_vector_search_config.py src/context_retriever/rag/vector_search/config.py
git commit -m "feat: add MultiQueryConfig with own env prefix"
```

---

### Task 3: Tests for `RerankingConfig`

**Files:**
- Modify: `tests/test_vector_search_config.py`

- [ ] **Step 1: Append the failing tests**

```python
from context_retriever.rag.vector_search.config import RerankingConfig


def test_reranking_config_defaults():
    config = RerankingConfig()
    assert config.reranker_type == "cross-encoder"
    assert config.model_provider == "cohere"
    assert config.model_name == "rerank-v4.0-fast"
    assert config.top_k == 10
    assert config.model_temperature == 0


def test_reranking_config_reads_env_vars(monkeypatch):
    monkeypatch.setenv("RAG__VECTOR_SEARCH__RERANKING__RERANKER_TYPE", "llm")
    monkeypatch.setenv("RAG__VECTOR_SEARCH__RERANKING__MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RAG__VECTOR_SEARCH__RERANKING__MODEL_NAME", "gpt-4o")
    monkeypatch.setenv("RAG__VECTOR_SEARCH__RERANKING__TOP_K", "20")
    config = RerankingConfig()
    assert config.reranker_type == "llm"
    assert config.model_provider == "openai"
    assert config.model_name == "gpt-4o"
    assert config.top_k == 20


def test_reranking_config_cross_encoder_requires_cohere():
    with pytest.raises(ValidationError, match="valid provider"):
        RerankingConfig(reranker_type="cross-encoder", model_provider="openai")


def test_reranking_config_llm_requires_openai():
    with pytest.raises(ValidationError, match="valid provider"):
        RerankingConfig(reranker_type="llm", model_provider="cohere")


def test_reranking_config_cross_encoder_cohere_is_valid():
    config = RerankingConfig(reranker_type="cross-encoder", model_provider="cohere")
    assert config.reranker_type == "cross-encoder"


def test_reranking_config_llm_openai_is_valid():
    config = RerankingConfig(reranker_type="llm", model_provider="openai")
    assert config.reranker_type == "llm"


def test_reranking_config_provider_api_key_from_global(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "test-cohere-key")
    config = RerankingConfig()  # defaults to cohere
    assert config.provider_api_key.get_secret_value() == "test-cohere-key"


def test_reranking_config_provider_api_key_prefixed_override_takes_priority(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "global-key")
    monkeypatch.setenv("RAG__VECTOR_SEARCH__RERANKING__COHERE_API_KEY", "override-key")
    config = RerankingConfig()
    assert config.provider_api_key.get_secret_value() == "override-key"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_vector_search_config.py -v -k "reranking_config"
```

Expected: `ImportError` — `RerankingConfig` does not exist yet.

---

### Task 4: Implement `RerankingConfig`

**Files:**
- Modify: `src/context_retriever/rag/vector_search/config.py`

- [ ] **Step 1: Add `RerankingConfig` after `MultiQueryConfig`, before `VectorSearchConfig`**

`model_validator` is already imported. Add:

```python
class RerankingConfig(CommonConfig):
    """Configuration for re-ranking retrieved documents."""

    model_config = SettingsConfigDict(env_prefix="rag__vector_search__reranking__", env_file=".env", extra="ignore", frozen=True)

    reranker_type: Literal["cross-encoder", "llm"] = Field(
        default="cross-encoder",
        description="The type of reranker to use.",
    )
    model_provider: Literal["cohere", "openai"] = Field(
        default="cohere",
        description="The provider of the model used to re-rank the retrieved documents.",
    )
    model_name: str = Field(
        default="rerank-v4.0-fast",
        description="The name of the model used to re-rank the retrieved documents.",
    )
    top_k: int = Field(
        default=10,
        description="The number of candidate documents to retrieve before re-ranking.",
    )
    model_temperature: float = Field(
        default=0,
        description="Temperature for the re-ranking model. Only used for LLM-based rerankers.",
    )

    _reranker_type2provider_map = {
        "cross-encoder": ("cohere",),
        "llm": ("openai",),
    }

    @model_validator(mode="after")
    def validate_reranking_settings(self) -> "RerankingConfig":
        valid_providers = self._reranker_type2provider_map[self.reranker_type]
        if self.model_provider not in valid_providers:
            raise ValueError(
                f"The valid provider(s) for {self.reranker_type!r} re-rankers are {valid_providers}"
            )
        return self

    @computed_field
    @property
    def provider_api_key(self) -> SecretStr:
        """API key for the reranking model provider."""
        return self._get_api_key_for_provider(self.model_provider)
```

- [ ] **Step 2: Run tests to verify they pass**

```bash
pytest tests/test_vector_search_config.py -v -k "reranking_config"
```

Expected: all 8 reranking tests PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_vector_search_config.py src/context_retriever/rag/vector_search/config.py
git commit -m "feat: add RerankingConfig with own env prefix and provider/type validation"
```

---

### Task 5: Tests for updated `VectorSearchConfig`

**Files:**
- Modify: `tests/test_vector_search_config.py`

- [ ] **Step 1: Append the failing tests**

```python
from context_retriever.rag.vector_search.config import VectorSearchConfig


def test_vector_search_config_has_nested_multi_query():
    config = VectorSearchConfig()
    assert isinstance(config.multi_query, MultiQueryConfig)
    assert config.multi_query.model_name == "gpt-5-nano"
    assert config.multi_query.n_alternative_queries == 3


def test_vector_search_config_has_nested_reranking():
    config = VectorSearchConfig()
    assert isinstance(config.reranking, RerankingConfig)
    assert config.reranking.model_name == "rerank-v4.0-fast"
    assert config.reranking.reranker_type == "cross-encoder"


def test_vector_search_config_effective_top_k_without_reranking():
    config = VectorSearchConfig(enable_reranking=False, top_k=5)
    assert config.effective_top_k == 5


def test_vector_search_config_effective_top_k_with_reranking(monkeypatch):
    monkeypatch.setenv("RAG__VECTOR_SEARCH__RERANKING__TOP_K", "15")
    config = VectorSearchConfig(enable_reranking=True)
    assert config.effective_top_k == 15


def test_vector_search_config_flat_reranking_fields_removed():
    config = VectorSearchConfig()
    assert not hasattr(config, "reranking_model_provider")
    assert not hasattr(config, "reranking_model_name")
    assert not hasattr(config, "reranking_top_k")
    assert not hasattr(config, "reranker_type")


def test_vector_search_config_flat_multi_query_fields_removed():
    config = VectorSearchConfig()
    assert not hasattr(config, "multi_query_model_provider")
    assert not hasattr(config, "multi_query_model_name")
    assert not hasattr(config, "n_alternative_queries")
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_vector_search_config.py -v -k "vector_search_config"
```

Expected: FAIL — `VectorSearchConfig` still has flat fields and no nested models.

---

### Task 6: Rewrite `VectorSearchConfig`

**Files:**
- Modify: `src/context_retriever/rag/vector_search/config.py`

- [ ] **Step 1: Replace the entire `VectorSearchConfig` class body**

```python
class VectorSearchConfig(CommonConfig):
    """Configuration for vector search."""

    model_config = SettingsConfigDict(env_prefix="rag__vector_search__", env_file=".env", extra="ignore", frozen=True)

    vector_store_type: Literal["chromadb"] = Field(
        default="chromadb",
        description="The type of the vector store used for vector search",
    )
    collection_name: str = Field(
        default="session_documents",
        description="The name of the collection in the vector store to store the document chunks",
    )
    embedding_model_provider: Literal["cohere", "openai"] = Field(
        default="openai",
        description="The provider of the model used to generate the embeddings",
    )
    embedding_model_name: str = Field(
        default="text-embedding-3-small",
        description="The name of the model used to generate the embeddings",
    )
    top_k: int = Field(
        default=3,
        description="The number of documents to return to the user",
    )
    enable_multi_query: bool = Field(
        default=False,
        description="Whether to enable multi-query retrieval",
    )
    enable_reranking: bool = Field(
        default=False,
        description="Whether to enable re-ranking of the retrieved documents",
    )
    multi_query: MultiQueryConfig = Field(
        default_factory=MultiQueryConfig,
        description="Configuration for multi-query retrieval",
    )
    reranking: RerankingConfig = Field(
        default_factory=RerankingConfig,
        description="Configuration for re-ranking",
    )

    @model_validator(mode="after")
    def validate_llm_provider(self) -> "VectorSearchConfig":
        if self.enable_multi_query:
            self._validate_chat_model_provider(
                model_provider_name=self.multi_query.model_provider,
                model_name=self.multi_query.model_name,
            )
        if self.enable_reranking and self.reranking.reranker_type == "llm":
            self._validate_chat_model_provider(
                model_provider_name=self.reranking.model_provider,
                model_name=self.reranking.model_name,
            )
        return self

    @computed_field
    @property
    def embedding_provider_api_key(self) -> SecretStr:
        """API key for the embedding model provider."""
        return self._get_api_key_for_provider(self.embedding_model_provider)

    @computed_field
    @property
    def effective_top_k(self) -> int:
        """Effective number of candidate documents to retrieve."""
        return self.reranking.top_k if self.enable_reranking else self.top_k
```

- [ ] **Step 2: Run all config tests**

```bash
pytest tests/test_vector_search_config.py -v
```

Expected: all tests PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_vector_search_config.py src/context_retriever/rag/vector_search/config.py
git commit -m "refactor: nest MultiQueryConfig and RerankingConfig inside VectorSearchConfig"
```

---

### Task 7: Update downstream files

**Files:**
- Modify: `src/context_retriever/rag/vector_search/_vector_stores/base_vector_store.py`
- Modify: `src/context_retriever/rag/vector_search/_reranking/_rerankers/__init__.py`
- Modify: `src/context_retriever/rag/vector_search/_reranking/_rerankers/llm_reranker.py`
- Modify: `src/context_retriever/rag/vector_search/_reranking/_rerankers/cohere_reranker.py`

- [ ] **Step 1: Update `base_vector_store.py` — `content_generator` property**

Replace:
```python
self._content_generator = VectorSearchContentGenerator(
    model_name=self.config.multi_query_model_name,
    model_provider=self.config.multi_query_model_provider,
    api_key=self.config.multi_query_provider_api_key,
)
```

With:
```python
self._content_generator = VectorSearchContentGenerator(
    model_name=self.config.multi_query.model_name,
    model_provider=self.config.multi_query.model_provider,
    api_key=self.config.multi_query.provider_api_key,
)
```

- [ ] **Step 2: Update `base_vector_store.py` — `_generate_alternative_queries` method**

Replace:
```python
alternative_queries = self.content_generator.generate_alternative_queries(
    query, n_queries=self.config.n_alternative_queries
)

n_alternative_queries = len(alternative_queries)
if n_alternative_queries != self.config.n_alternative_queries:
```

With:
```python
alternative_queries = self.content_generator.generate_alternative_queries(
    query, n_queries=self.config.multi_query.n_alternative_queries
)

n_alternative_queries = len(alternative_queries)
if n_alternative_queries != self.config.multi_query.n_alternative_queries:
```

- [ ] **Step 3: Update `_reranking/_rerankers/__init__.py`**

Replace the full `get_reranker` function:

```python
def get_reranker(config: "VectorSearchConfig") -> "BaseReRanker":
    if config.reranking.reranker_type == "cross-encoder":
        from .cohere_reranker import CohereReRanker
        return CohereReRanker(config)
    elif config.reranking.reranker_type == "llm":
        from .llm_reranker import LLMReRanker
        return LLMReRanker(config)

    reranker_types = config.reranking.reranker_type.__args__
    raise ValueError(f"Invalid re-ranker type {config.reranking.reranker_type!r}. Accepted types are {reranker_types}")
```

- [ ] **Step 4: Update `llm_reranker.py` — `__init__`**

Replace:
```python
def __init__(self, config: "VectorSearchConfig"):
    self.config = config
    super().__init__(
        model_provider=config.reranking_model_provider,
        model_name=config.reranking_model_name,
        api_key=self.config.reranking_provider_api_key,
        temperature=self.config.reranking_model_temperature
    )
```

With:
```python
def __init__(self, config: "VectorSearchConfig"):
    self.config = config
    super().__init__(
        model_provider=config.reranking.model_provider,
        model_name=config.reranking.model_name,
        api_key=config.reranking.provider_api_key,
        temperature=config.reranking.model_temperature,
    )
```

- [ ] **Step 5: Update `cohere_reranker.py`**

Replace the full class body:

```python
class CohereReRanker(BaseReRanker):
    def __init__(self, config: "VectorSearchConfig"):
        self.config = config
        self.client = cohere.ClientV2(api_key=self.config.reranking.provider_api_key.get_secret_value())
        self._validate_model()

    def rerank(self, query: str, docs: "RetrievedDocuments") -> RetrievedDocuments:
        response = self.client.rerank(
            model=self.config.reranking.model_name, query=query, documents=[doc.text for doc in docs]
        )
        id_to_ranking_map = {chunk.id: result.index for chunk, result in zip(docs, response.results)}
        return sorted(docs, key=lambda doc: id_to_ranking_map.get(doc.id, len(docs)))

    def _validate_model(self):
        try:
            self.client.models.get(model=self.config.reranking.model_name)
        except cohere.NotFoundError as nfe:
            raise ValueError(nfe.body["message"])
```

- [ ] **Step 6: Run all tests**

```bash
pytest tests/ -v
```

Expected: all tests PASS.

- [ ] **Step 7: Commit**

```bash
git add src/context_retriever/rag/vector_search/_vector_stores/base_vector_store.py \
        src/context_retriever/rag/vector_search/_reranking/_rerankers/__init__.py \
        src/context_retriever/rag/vector_search/_reranking/_rerankers/llm_reranker.py \
        src/context_retriever/rag/vector_search/_reranking/_rerankers/cohere_reranker.py
git commit -m "refactor: update downstream files to use nested config access paths"
```

---

### Task 8: Update `.env.example`

**Files:**
- Modify: `.env.example`

- [ ] **Step 1: Replace the multi-query block**

Replace:
```dotenv
# Only used when ENABLE_MULTI_QUERY=true
RAG__VECTOR_SEARCH__MULTI_QUERY_MODEL_PROVIDER=openai
RAG__VECTOR_SEARCH__MULTI_QUERY_MODEL_NAME=gpt-5-nano
RAG__VECTOR_SEARCH__N_ALTERNATIVE_QUERIES=3
```

With:
```dotenv
# Only used when ENABLE_MULTI_QUERY=true
RAG__VECTOR_SEARCH__MULTI_QUERY__MODEL_PROVIDER=openai
RAG__VECTOR_SEARCH__MULTI_QUERY__MODEL_NAME=gpt-5-nano
RAG__VECTOR_SEARCH__MULTI_QUERY__N_ALTERNATIVE_QUERIES=3
# RAG__VECTOR_SEARCH__MULTI_QUERY__OPENAI_API_KEY=   # overrides global OPENAI_API_KEY for multi-query
```

- [ ] **Step 2: Replace the reranking block**

Replace:
```dotenv
# Only used when ENABLE_RERANKING=true
# Reranker type: "cross-encoder" (provider: cohere) | "llm" (provider: openai)
RAG__VECTOR_SEARCH__RERANKER_TYPE=cross-encoder
RAG__VECTOR_SEARCH__RERANKING_MODEL_PROVIDER=cohere
RAG__VECTOR_SEARCH__RERANKING_MODEL_NAME=gpt-5-nano
RAG__VECTOR_SEARCH__RERANKING_TOP_K=10
RAG__VECTOR_SEARCH__RERANKING_MODEL_TEMPERATURE=0
```

With:
```dotenv
# Only used when ENABLE_RERANKING=true
# Reranker type: "cross-encoder" (provider: cohere) | "llm" (provider: openai)
RAG__VECTOR_SEARCH__RERANKING__RERANKER_TYPE=cross-encoder
RAG__VECTOR_SEARCH__RERANKING__MODEL_PROVIDER=cohere
RAG__VECTOR_SEARCH__RERANKING__MODEL_NAME=rerank-v4.0-fast
RAG__VECTOR_SEARCH__RERANKING__TOP_K=10
RAG__VECTOR_SEARCH__RERANKING__MODEL_TEMPERATURE=0
# RAG__VECTOR_SEARCH__RERANKING__COHERE_API_KEY=   # overrides global COHERE_API_KEY for reranking
# RAG__VECTOR_SEARCH__RERANKING__OPENAI_API_KEY=   # overrides global OPENAI_API_KEY for reranking (llm reranker)
```

- [ ] **Step 3: Commit**

```bash
git add .env.example
git commit -m "chore: update .env.example env var names for nested config prefixes"
```
