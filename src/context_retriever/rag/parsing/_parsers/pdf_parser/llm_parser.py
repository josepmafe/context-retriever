from typing import TYPE_CHECKING

from ..base_parser import BaseDocumentParser

if TYPE_CHECKING:
    import pathlib
    from ... import ParsedDocument


class LLMBasedPDFParser(BaseDocumentParser):
    """LLM-based PDF parser (not yet implemented).

    Placeholder that raises :class:`NotImplementedError` to signal that this
    parser variant is planned but not available yet.  Use
    :class:`~context_retriever.rag.parsing._parsers.pdf_parser.deterministic_parser.DeterministicPDFParser`
    instead.
    """

    def parse(self, pdf_fp: "pathlib.Path") -> "ParsedDocument":
        raise NotImplementedError(
            "LLM-based PDF parsing is not yet implemented. Please use the deterministic parser instead."
        )
