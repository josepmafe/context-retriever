import abc
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pathlib
    from .. import ParsedDocument, ParsingConfig


# TODO: create timing decorator to log the time taken by each parser, and it to child classes using a meta-class
class BaseDocumentParser(abc.ABC):
    """Abstract base class for all document parsers.

    Subclasses must implement :meth:`parse` to convert a document file into a
    :class:`~context_retriever.rag.parsing.model.ParsedDocument`.
    """

    def __init__(self, config: "ParsingConfig"):
        self.config = config

    @abc.abstractmethod
    def parse(self, document_fp: "pathlib.Path") -> "ParsedDocument":
        """Parse a document and return the parsed content as a markdown-formatted string."""
        ...
