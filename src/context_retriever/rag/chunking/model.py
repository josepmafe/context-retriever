import hashlib
import re
import unicodedata
from typing import TYPE_CHECKING, Literal, Self, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

if TYPE_CHECKING:
    from ..parsing.model import ParsedDocument


CHUNK_MIN_LENGTH = 50


class ChunkMetadata(BaseModel):
    """Metadata for a chunk of text"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int = Field(ge=0, description="The index of the chunk within the document")
    n_chunks: int = Field(ge=0, description="The number of chunks within the document")
    start_pos: int = Field(ge=0, description="The starting character position of the chunk in the original document")
    end_pos: int = Field(ge=0, description="The ending character position of the chunk in the original document")
    file_name: str = Field(description="The name of the file this chunk belongs to")
    format: Literal["text", "html", "markdown"] = Field(description="The format of the chunk content")
    summary: str | None = Field(default=None, description="The summary of the chunk")
    topics: list[str] | None = Field(default=None, description="The main topics covered by the chunk")
    page_numbers: list[int] | None = Field(default=None, description="List of all page numbers this chunk belongs to")
    section_headings: list[tuple[int, str]] | None = Field(
        default=None,
        description="List of all section headings from the root to the current section",
    )

    @computed_field
    @property
    def char_count(self) -> int:
        """The length of the chunk in characters"""
        return self.end_pos - self.start_pos

    @computed_field
    @property
    def file_type(self) -> str:
        """The file_type of the file the chunk belongs to, derived from the file name extension"""
        return self.file_name.rsplit(".", maxsplit=1)[-1]

    @computed_field
    @property
    def page_number(self) -> int | None:
        """The primary page number for the chunk, defined as the first page number in the list of page numbers"""
        return self.page_numbers[0] if self.page_numbers else None

    @computed_field
    @property
    def section_level(self) -> int | None:
        """The section level for the chunk, defined as the lowest level the chunk belongs to"""
        if not self.section_headings:
            return None

        lowest_level = max(level for level, _ in self.section_headings)
        return lowest_level

    @computed_field
    @property
    def section_heading(self) -> str | None:
        """The primary section heading for the chunk, defined as the heading of the first section with the lowest level the chunk belongs to"""
        section_level = self.section_level
        if section_level is None:
            return None

        lowest_level_titles = [title for level, title in self.section_headings if level == section_level]
        heading_prefix = "#" * section_level
        return f"{heading_prefix} {lowest_level_titles[0]}"

    @model_validator(mode="after")
    def validate_chunk_index(self) -> Self:
        if self.index > self.n_chunks:
            raise ValueError(
                f"Chunk index {self.index} must be less or equal than the total number of chunks {self.n_chunks}"
            )
        return self

    @model_validator(mode="after")
    def validate_chunk_positions(self) -> Self:
        if self.start_pos >= self.end_pos:
            raise ValueError(f"Chunk start position {self.start_pos} must be less than end position {self.end_pos}")
        return self

    @field_validator("page_numbers")
    @classmethod
    def validate_page_numbers(cls, v):
        if v:
            # Ensure page numbers are sorted and unique
            return sorted(set(v))
        return v

    @field_validator("section_headings")
    @classmethod
    def validate_section_headings(cls, v):
        if v:
            # Ensure heading sections are sorted by level and unique
            return sorted(set(v), key=lambda x: x[0])
        return v

    @classmethod
    def from_raw_input(
        cls,
        idx: int,
        n_chunks: int,
        chunk_start_position: int,
        chunk_end_position: int,
        format: str,
        document: "ParsedDocument",
        summary: str | None = None,
        topics: list[str] | None = None,
    ) -> "ChunkMetadata":
        chunk_pages = document.get_pages_by_position(chunk_start_position, chunk_end_position)
        chunk_sections = document.get_sections_by_position(chunk_start_position, chunk_end_position)
        return cls(
            index=idx,
            n_chunks=n_chunks,
            start_pos=chunk_start_position,
            end_pos=chunk_end_position,
            page_numbers=chunk_pages,
            section_headings=chunk_sections,
            file_name=document.metadata.file_name,
            format=format,
            summary=summary,
            topics=topics,
        )


class Chunk(BaseModel):
    """A chunk of text with associated metadata"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, description="A unique identifier for the chunk, as ``<file_name>_<N>``")
    text: str = Field(min_length=CHUNK_MIN_LENGTH, description="The text content of the chunk")
    metadata: ChunkMetadata = Field(description="Metadata associated with the chunk")

    @computed_field
    @property
    def hash(self) -> str:
        """A hash of the chunk's text content for deduplication purposes"""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @model_validator(mode="after")
    def validate_chunk_id(self) -> Self:
        file_name = self.metadata.file_name
        formatted_file_name = self._format_file_name(file_name)

        expected_pattern = rf"{formatted_file_name}_\d+"
        if not re.fullmatch(expected_pattern, self.id):
            raise ValueError(
                f"Chunk id {self.id!r} must match the pattern {expected_pattern!r}, "
                f"based on the file name {file_name!r}"
            )
        return self

    @classmethod
    def from_raw_input(
        cls,
        idx: int,
        raw_chunk: str,
        chunk_metadata: ChunkMetadata,
    ) -> "Chunk":
        """Create a Chunk instance from raw input data"""
        chunk_id = f"{cls._format_file_name(chunk_metadata.file_name)}_{idx}"
        return cls(id=chunk_id, text=raw_chunk, metadata=chunk_metadata)

    @staticmethod
    def _format_file_name(file_name: str) -> str:
        """Format the file name to be used in the chunk id, e.g. by removing spaces and special characters"""
        # TODO: Two distinct filenames can produce the same formatted name (e.g. accents stripped,
        # non-word chars collapsed to underscores), causing chunk ID collisions. When multiple
        # documents are indexed in the same session, their chunk IDs may silently overwrite each
        # other in ChromaDB. Consider validating uniqueness of formatted names across the batch
        # before inserting, or incorporating a content hash / counter suffix into the ID.

        def _remove_accents(input_str):
            nfkd_form = unicodedata.normalize("NFKD", input_str)
            return "".join([c for c in nfkd_form if not unicodedata.combining(c)])

        file_stem, _ = file_name.rsplit(".", maxsplit=1)
        formatted_file_name = re.sub(r"\W+", "_", _remove_accents(file_stem)).lower()
        return formatted_file_name


ChunkedDocument: TypeAlias = list[Chunk]
