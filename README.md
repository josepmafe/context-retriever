# Context retriever

Parse a file and get its most relevant chunks with respect a given query. You can do it as a CLI tool or via the GUI.

> [!NOTE]  
> For now we support only PDF files.

## How it works

1. **Parse** — extracts text from the PDF
2. **Chunk** — splits the text into overlapping chunks
3. **Embed & retrieve** — stores chunks in a vector store and retrieves the most relevant ones for a query

## How-to

### Installation

The preferred way of installing is using `uv`. Simply run
```bash
# install minimum dependencies, if you want to use it only as CLI tool
uv sync 

# install also GUI dependencies
uv sync --group gui
```

If you prefer to use `pip`, do the following
```bash
# create a virtual environment
python -m venv .venv

# activate the environment
source .venv/bin/activate

# install the dependencies (note this will also install GUI-related dependencies)
pip install -r requirements.txt

# install the project itself
pip install -e .
```

### Usage

> [!IMPORTANT]
>Create a `.env` file in the project root with the required keys:
> - `OPENAI_API_KEY` — always required
> - `COHERE_API_KEY` — only needed if re-ranking is enabled

You need to start the app from the CLI. If you are using `uv`, just run one of the following

```bash
# invoke it with defaults
uv run main.py

# use it without the GUI
uv run main.py --disable-gui

# use extra features (also available in the GUI)
uv run main.py --disable-gui --enable-multi-query --enable-reranking

# explore all options
uv run main.py --help
```

Otherwise
```bash
# activate the environment (if you have not done it already)
source .venv/bin/activate

# run the app
python3 main.py
```


About the extra features:
- `--enable-multi-query` generates alternative phrasings of your query to improve recall.
- `--enable-reranking` re-scores retrieved chunks for better precision.

### Developing

If you want to contribute, make sure you can run the linting and testing commands, i.e.,

```bash
# linting
uv run ruff check
uv run ruff format

# tests
uv run pytest
```

> [!NOTE]  
> We skip integration tests by default, since they make actual API calls if the API keys are set. If you want to run all tests, you just need to override the default marker defined in the `pyproject.toml` file, i.e., 
> ```bash
> uv run pytest -m ""
> ```


## Configuration

> [!TIP]  
> See `.env.example` for an exhaustive list of the configuration options available.

All settings can be overridden via environment variables (or `.env`). The most useful ones:

| Variable | Default | Description |
|---|---|---|
| `RAG__PARSING__PARSER_TYPE` | `deterministic` | `deterministic` or `llm` |
| `RAG__CHUNKING__CHUNK_SIZE` | `1000` | Tokens per chunk |
| `RAG__CHUNKING__CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `RAG__VECTOR_SEARCH__EMBEDDING_MODEL_NAME` | `text-embedding-3-small` | Embedding model |
| `RAG__VECTOR_SEARCH__TOP_K` | `3` | Chunks returned |

## Final notes

The implementation of all code in the `src` folder is mine, but I did use Claude Code to generate the tests and write/update docstrings. 

Claude also identified some small bugs in the parsing logic, more precisely in the generation of the `pos_to_page_map` and the `pos_to_section_map` attributes of the `DocumentMetadata`.