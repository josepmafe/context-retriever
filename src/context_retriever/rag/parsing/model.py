from typing import TypeAlias, Literal
from pydantic import BaseModel, Field


CharRange: TypeAlias = tuple[int, int]
SectionInfo: TypeAlias = tuple[int, str]  # (section_level, section_name)


class TableOfContentsEntry(BaseModel):
    """A table of contents entry."""

    page_number: int
    level: int
    title: str


class DocumentTableOfContents(BaseModel):
    """A table of contents for a document."""

    entries: list[TableOfContentsEntry] = Field(description="The entries in the table of contents.")

    @classmethod
    def from_raw_input(cls, raw_entries: list[tuple[int, str, int]]) -> "DocumentTableOfContents":
        """Create a DocumentTableOfContents from a list of raw entries."""
        entries = [TableOfContentsEntry(level=entry[0], title=entry[1], page_number=entry[2]) for entry in raw_entries]
        return cls(entries=entries)


class DocumentMetadata(BaseModel):
    """Metadata for a document."""

    file_name: str = Field(description="The name of the original document file.")
    format: Literal["html", "markdown", "text"] = Field(description="The format of the original document content")
    page_count: int = Field(description="The total number of pages in the original document.")
    pos_to_page_map: dict[CharRange, int] = Field(
        description="A mapping from character position ranges (start, end) to page numbers in the parsed content."
    )
    pos_to_section_map: dict[CharRange, SectionInfo] = Field(
        description="A mapping from character position ranges (start, end) to section info (level, name) in the parsed content."
    )


class ParsedDocument(BaseModel):
    """A parsed document."""

    content: str = Field(description="The content of the document, in Markdown format.")
    toc: DocumentTableOfContents = Field(description="The table of contents for the document, if available.")
    metadata: DocumentMetadata = Field(description="Metadata for the document.")

    @classmethod
    def from_raw_input(
        cls,
        content: str,
        raw_toc: list,
        file_name: str,
        format: str,
        page_count: int,
        pos2page_map: dict[CharRange, int],
        pos2section_map: dict[CharRange, SectionInfo],
    ) -> "ParsedDocument":
        """Create a ParsedDocument from raw input."""
        toc = DocumentTableOfContents.from_raw_input(raw_toc)
        metadata = DocumentMetadata(
            file_name=file_name,
            format=format,
            page_count=page_count,
            pos_to_page_map=pos2page_map,
            pos_to_section_map=pos2section_map,
        )
        return cls(content=content, toc=toc, metadata=metadata)

    def get_pages_by_position(self, *char_positions: int) -> list[int]:
        """Get the page number(s) for a given character position."""
        pages = set()
        for char_position in char_positions:
            for (start_pos, end_pos), page_number in self.metadata.pos_to_page_map.items():
                if start_pos <= char_position < end_pos:
                    pages.add(page_number)
        return sorted(pages)

    def get_sections_by_position(self, *char_positions: int) -> list[SectionInfo]:
        """Return the unique section(s) that contain any of *char_positions*, preserving order."""
        sections = []
        for char_position in char_positions:
            for (start_pos, end_pos), section_info in self.metadata.pos_to_section_map.items():
                if start_pos <= char_position < end_pos:
                    sections.append(section_info)
        return list(dict.fromkeys(sections))
