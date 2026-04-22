# Vector Search Config Refactor — Design Spec

**Date:** 2026-04-08

## Goal

Extract `MultiQueryConfig` and `RerankingConfig` from `VectorSearchConfig` into dedicated nested Pydantic-settings classes, improving cohesion and making each config unit self-contained.

---

## Architecture

All three classes live in `src/context_retriever/rag/vector_search/config.py`. No new files are created.

### `MultiQueryConfig(CommonConfig)`

`env_prefix = "rag__vector_search__multi_query__"`

Fields:
- `model_provider: Literal["openai"]` — default `"openai"`
- `model_name: str` — default `"gpt-5-nano"`
- `n_alternative_queries: int` — default `3`

Computed field:
- `provider_api_key: SecretStr` — delegates to `_get_api_key_for_provider`

No validator — the enable-gate (`enable_multi_query`) lives on the parent and cannot be accessed from here.

---

### `RerankingConfig(CommonConfig)`

`env_prefix = "rag__vector_search__reranking__"`

Fields:
- `reranker_type: Literal["cross-encoder", "llm"]` — default `"cross-encoder"`
- `model_provider: Literal["cohere", "openai"]` — default `"cohere"`
- `model_name: str` — default `"rerank-v4.0-fast"`
- `top_k: int` — default `10`
- `model_temperature: float` — default `0`

Class attribute:
- `_reranker_type2provider_map` — moved from `VectorSearchConfig`

Validator:
- `validate_reranking_settings` — moved from `VectorSearchConfig`, drops the `if enable_reranking` guard (type/provider consistency is always valid to enforce)

Computed field:
- `provider_api_key: SecretStr` — delegates to `_get_api_key_for_provider`

---

### `VectorSearchConfig(CommonConfig)` — changes

Two new nested fields replacing the flat reranking/multi-query fields:

```python
multi_query: MultiQueryConfig = Field(default_factory=MultiQueryConfig)
reranking: RerankingConfig = Field(default_factory=RerankingConfig)
```

Unchanged fields: `vector_store_type`, `collection_name`, `embedding_model_provider`, `embedding_model_name`, `top_k`, `enable_multi_query`, `enable_reranking`, `embedding_provider_api_key`.

Updated computed field:
- `effective_top_k` → `self.reranking.top_k if self.enable_reranking else self.top_k`

Updated validator (`validate_llm_provider`):
- `self.multi_query.model_provider` / `self.multi_query.model_name`
- `self.reranking.model_provider` / `self.reranking.model_name`

Removed: all flat `multi_query_*` and `reranking_*` fields, `_reranker_type2provider_map`, `validate_reranking_settings`, `multi_query_provider_api_key`, `reranking_provider_api_key` computed fields.

---

## Env Var Renames

| Old | New |
|-----|-----|
| `RAG__VECTOR_SEARCH__MULTI_QUERY_MODEL_PROVIDER` | `RAG__VECTOR_SEARCH__MULTI_QUERY__MODEL_PROVIDER` |
| `RAG__VECTOR_SEARCH__MULTI_QUERY_MODEL_NAME` | `RAG__VECTOR_SEARCH__MULTI_QUERY__MODEL_NAME` |
| `RAG__VECTOR_SEARCH__N_ALTERNATIVE_QUERIES` | `RAG__VECTOR_SEARCH__MULTI_QUERY__N_ALTERNATIVE_QUERIES` |
| `RAG__VECTOR_SEARCH__RERANKER_TYPE` | `RAG__VECTOR_SEARCH__RERANKING__RERANKER_TYPE` |
| `RAG__VECTOR_SEARCH__RERANKING_MODEL_PROVIDER` | `RAG__VECTOR_SEARCH__RERANKING__MODEL_PROVIDER` |
| `RAG__VECTOR_SEARCH__RERANKING_MODEL_NAME` | `RAG__VECTOR_SEARCH__RERANKING__MODEL_NAME` |
| `RAG__VECTOR_SEARCH__RERANKING_TOP_K` | `RAG__VECTOR_SEARCH__RERANKING__TOP_K` |
| `RAG__VECTOR_SEARCH__RERANKING_MODEL_TEMPERATURE` | `RAG__VECTOR_SEARCH__RERANKING__MODEL_TEMPERATURE` |

`.env.example` is updated to match.

---

## Downstream File Changes

| File | Changes |
|------|---------|
| `_vector_stores/base_vector_store.py` | `config.multi_query_*` → `config.multi_query.*`, `config.n_alternative_queries` → `config.multi_query.n_alternative_queries` |
| `_reranking/_rerankers/__init__.py` | `config.reranker_type` → `config.reranking.reranker_type` |
| `_reranking/_rerankers/llm_reranker.py` | `config.reranking_*` → `config.reranking.*` |
| `_reranking/_rerankers/cohere_reranker.py` | `config.reranking_provider_api_key` → `config.reranking.provider_api_key`, `config.reranking_model_name` → `config.reranking.model_name` |

No changes needed in `chromadb_vector_store.py`, `pipeline.py`, `vector_store.py`, or any UI files.
