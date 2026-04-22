from typing import TYPE_CHECKING

from ._parsers import get_parser
from .._shared.observability import log_time

if TYPE_CHECKING:
    import pathlib

    from .config import ParsingConfig
    from .model import ParsedDocument
    from ._parsers.base_parser import BaseDocumentParser


class DocumentParser:
    """High-level document parser that delegates to the appropriate format-specific parser.

    Parser instances are cached per document type to avoid redundant initialisation
    when processing multiple documents of the same format in sequence.
    """

    def __init__(self, config: "ParsingConfig"):
        self.config = config
        self._parser_cache: "dict[str, BaseDocumentParser]" = {}

    @log_time(msg="Parsed document")
    def parse(self, document_fp: "pathlib.Path") -> "ParsedDocument":
        """Parse a document and return a ParsedDocument."""
        if not document_fp.stat().st_size:
            raise ValueError(f"Cannot parse {document_fp.name!r}: file is empty")

        parser = self._get_parser(document_fp)
        return parser.parse(document_fp)

    def _get_parser(self, document_fp: "pathlib.Path") -> "BaseDocumentParser":
        """Get the parser for the given document type, reusing a cached instance for the same type."""
        document_type = document_fp.suffix.lower().lstrip(".")
        if document_type not in self._parser_cache:
            self._parser_cache[document_type] = get_parser(document_type, self.config)
        return self._parser_cache[document_type]
