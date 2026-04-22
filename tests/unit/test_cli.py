"""
Tests for cli.py helper functions.

Covers all pure-logic helpers. `main()` is orchestration over pipeline.py
and is covered by integration tests — not unit-tested here.
"""

from unittest.mock import MagicMock, patch

import pytest

from context_retriever.rag.cli import (
    _ask_for_bool_flag,
    _ask_for_file,
    _ask_for_query,
    _display_retrieved_chunks,
    _is_file_valid,
    _is_query_valid,
)


# ---------------------------------------------------------------------------
# _is_file_valid
# ---------------------------------------------------------------------------


def test_is_file_valid_returns_true_for_existing_pdf(sample_pdf_path):
    assert _is_file_valid(str(sample_pdf_path)) is True


def test_is_file_valid_returns_false_for_unsupported_extension(tmp_path):
    fake_file = tmp_path / "document.xyz"
    fake_file.touch()
    assert _is_file_valid(str(fake_file)) is False


def test_is_file_valid_returns_false_for_nonexistent_file(tmp_path):
    assert _is_file_valid(str(tmp_path / "missing.pdf")) is False


# ---------------------------------------------------------------------------
# _is_query_valid
# ---------------------------------------------------------------------------


def test_is_query_valid_returns_true_for_non_empty_string():
    assert _is_query_valid("What is machine learning?") is True


def test_is_query_valid_returns_false_for_empty_string():
    assert _is_query_valid("") is False


# ---------------------------------------------------------------------------
# _ask_for_bool_flag
# ---------------------------------------------------------------------------


def test_ask_for_bool_flag_returns_true_for_yes():
    with patch("builtins.input", return_value="yes"):
        assert _ask_for_bool_flag("Enable X?") is True


@pytest.mark.parametrize("value", ["no", "YES", "y", "1", ""])
def test_ask_for_bool_flag_returns_false_for_non_yes(value):
    with patch("builtins.input", return_value=value):
        assert _ask_for_bool_flag("Enable X?") is False


# ---------------------------------------------------------------------------
# _ask_for_file
# ---------------------------------------------------------------------------


def test_ask_for_file_returns_path_on_first_valid_input(sample_pdf_path):
    with patch("builtins.input", return_value=str(sample_pdf_path)):
        result = _ask_for_file()
    assert result == str(sample_pdf_path)


def test_ask_for_file_retries_until_valid_path_provided(sample_pdf_path):
    with patch("builtins.input", side_effect=["nonexistent.pdf", str(sample_pdf_path)]):
        result = _ask_for_file()
    assert result == str(sample_pdf_path)


def test_ask_for_file_raises_after_max_tries():
    with patch("builtins.input", return_value="nonexistent.pdf"):
        with pytest.raises(RuntimeError, match="Maximum number of retries"):
            _ask_for_file(max_tries=3)


# ---------------------------------------------------------------------------
# _ask_for_query
# ---------------------------------------------------------------------------


def test_ask_for_query_returns_query_on_first_valid_input():
    with patch("builtins.input", return_value="What is AI?"):
        result = _ask_for_query()
    assert result == "What is AI?"


def test_ask_for_query_retries_until_non_empty_input():
    with patch("builtins.input", side_effect=["", "", "valid query"]):
        result = _ask_for_query()
    assert result == "valid query"


def test_ask_for_query_raises_after_max_tries():
    with patch("builtins.input", return_value=""):
        with pytest.raises(RuntimeError, match="Maximum number of retries"):
            _ask_for_query(max_tries=3)


# ---------------------------------------------------------------------------
# _display_retrieved_chunks
# ---------------------------------------------------------------------------


def test_display_retrieved_chunks_includes_chunk_id(capsys):
    doc = MagicMock()
    doc.id = "chunk_42"
    doc.text = "Some retrieved text."
    doc.metadata.model_dump_json.return_value = '{"file_name": "doc.pdf"}'

    _display_retrieved_chunks([doc])

    assert "chunk_42" in capsys.readouterr().out


def test_display_retrieved_chunks_includes_chunk_text(capsys):
    doc = MagicMock()
    doc.id = "chunk_0"
    doc.text = "Unique content xyz."
    doc.metadata.model_dump_json.return_value = "{}"

    _display_retrieved_chunks([doc])

    assert "Unique content xyz." in capsys.readouterr().out


def test_display_retrieved_chunks_empty_list_prints_header(capsys):
    _display_retrieved_chunks([])
    assert "Retrieved Chunks" in capsys.readouterr().out
