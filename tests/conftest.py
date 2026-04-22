import pathlib

import pytest


FIXTURES_DIR = pathlib.Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def sample_pdf_path() -> pathlib.Path:
    """Absolute path to the small sample PDF checked into the repo."""
    return FIXTURES_DIR / "sample.pdf"


@pytest.fixture(scope="session")
def sample_no_toc_pdf_path() -> pathlib.Path:
    """Absolute path to a PDF for which pymupdf cannot infer a ToC."""
    return FIXTURES_DIR / "sample_no_toc.pdf"


@pytest.fixture
def sample_markdown() -> str:
    """A short multi-heading markdown string for chunking unit tests."""
    return (
        "# Introduction\n\n"
        "This is the introduction section with some content about the topic.\n\n"
        "## Background\n\n"
        "Here we describe the background and context of the problem.\n"
        "It has multiple sentences to ensure the chunk is long enough.\n\n"
        "## Methodology\n\n"
        "This section explains the methodology used in this document.\n"
        "We detail each step carefully to ensure reproducibility.\n\n"
        "# Results\n\n"
        "The results section presents our findings in detail.\n"
        "Multiple observations were recorded and analysed.\n\n"
        "## Discussion\n\n"
        "In this section we interpret the results and draw conclusions.\n"
        "We compare against prior work and note differences.\n"
    )
