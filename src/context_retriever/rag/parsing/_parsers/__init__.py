import enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base_parser import BaseDocumentParser
    from ..config import ParsingConfig


class DocumentTypes(enum.StrEnum):
    PDF = enum.auto()


def get_parser(document_type: str, config: "ParsingConfig") -> "BaseDocumentParser":
    """Return the parser for *document_type* initialised with *config*.

    Raises:
        ValueError: If *document_type* is not in :class:`DocumentTypes`.
    """
    if document_type == DocumentTypes.PDF:
        from .pdf_parser import get_pdf_parser

        return get_pdf_parser(config)

    raise ValueError(f"Unsupported document type: {document_type!r}. Accepted types: {list(DocumentTypes)}")
