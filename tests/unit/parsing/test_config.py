from context_retriever.rag.parsing.config import ParsingConfig


def test_env_prefix_is_respected(monkeypatch):
    """RAG__PARSING__* env vars are picked up by the config."""
    monkeypatch.setenv("RAG__PARSING__PARSER_TYPE", "llm")
    monkeypatch.setenv("RAG__PARSING__INCLUDE_IMAGES", "true")
    config = ParsingConfig()
    assert config.parser_type == "llm"
    assert config.include_images is True
