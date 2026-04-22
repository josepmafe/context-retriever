from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..base_parser import BaseDocumentParser
    from ... import ParsingConfig


def get_pdf_parser(config: "ParsingConfig") -> "BaseDocumentParser":
    """Get the PDF parser."""

    if config.parser_type == "deterministic":
        from .deterministic_parser import DeterministicPDFParser

        return DeterministicPDFParser(config)

    elif config.parser_type == "llm":
        from .llm_parser import LLMBasedPDFParser

        return LLMBasedPDFParser(config)

    else:
        raise ValueError(f"Unsupported parser type: {config.parser_type!r}")
