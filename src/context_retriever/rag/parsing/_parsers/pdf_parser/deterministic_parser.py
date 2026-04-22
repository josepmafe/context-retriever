import logging
import pathlib
import re

import pymupdf
import pymupdf4llm

from ..base_parser import BaseDocumentParser
from ...model import ParsedDocument


logger = logging.getLogger(__name__)


class DeterministicPDFParser(BaseDocumentParser):
    """Rule-based PDF parser built on top of ``pymupdf`` and ``pymupdf4llm``.

    Converts each page to Markdown and builds character-position maps for
    pages and sections so that downstream chunkers can attach accurate
    provenance metadata to each chunk.  Documents with an embedded table of
    contents are handled differently from those without one:

    * **With TOC**: pages are converted individually and section boundaries are
      derived directly from the TOC entries.
    * **Without TOC**: the whole document is converted at once, page markers are
      used to reconstruct the page map, and Markdown headings are used to
      synthesise a surrogate TOC.
    """

    def parse(self, document_fp: pathlib.Path) -> ParsedDocument:
        """Parse *document_fp* and return a :class:`~context_retriever.rag.parsing.model.ParsedDocument`."""
        with pymupdf.open(document_fp) as document:
            logger.info("Identified %d page(s) in %r document", document.page_count, document_fp.name)
            parsed_content, raw_toc, pos2page_map, pos2section_map = self._parse(document)
            return ParsedDocument.from_raw_input(
                content=parsed_content,
                raw_toc=raw_toc,
                file_name=document_fp.name,
                format="markdown",
                page_count=document.page_count,
                pos2page_map=pos2page_map,
                pos2section_map=pos2section_map,
            )

    def _parse(self, document: pymupdf.Document) -> tuple[str, list, dict, dict]:
        """Return ``(content, toc, pos2page_map, pos2section_map)`` for *document*.

        Dispatches to :meth:`_parse_with_toc` when the document embeds a table
        of contents, otherwise to :meth:`_parse_without_toc`.
        """
        document_toc = document.get_toc()
        if document_toc:
            parsed_content, pos2page_map, pos2section_map = self._parse_with_toc(document)
        else:
            parsed_content, document_toc, pos2page_map, pos2section_map = self._parse_without_toc(document)

        parsed_content = re.sub(r"\n{3,}", "\n\n", parsed_content)
        parsed_content = re.sub(r"[ \t]+", " ", parsed_content)

        return parsed_content, document_toc, pos2page_map, pos2section_map

    def _parse_with_toc(self, document: pymupdf.Document) -> tuple[str, dict, dict]:
        """Parse a document that contains an embedded table of contents.

        Returns ``(md_content, pos2page_map, pos2section_map)``.
        """
        parsed_pdf_page_chunks = pymupdf4llm.to_markdown(
            document,
            page_chunks=True,
            page_separators=False,
            write_images=self.config.include_images,
            header=self.config.include_headers,
            footer=self.config.include_footers,
        )

        md_content_pages = self._get_pages_md_content(parsed_pdf_page_chunks)
        md_content = "\n".join(md_content_pages)

        pos2page_map = self._get_pos_to_page_map(md_content_pages, page_separator="\n")
        pos2section_map = self._get_pos_to_section_map(document.get_toc(), md_content)

        return md_content, pos2page_map, pos2section_map

    def _get_pages_md_content(self, page_chunks: list[dict]) -> list[str]:
        """Convert raw ``pymupdf4llm`` page chunks to clean Markdown strings.

        Section headers detected by the TOC are re-inserted as proper Markdown
        headings (``# Title``) to replace the bold-only fallback (``**Title**``)
        that ``pymupdf4llm`` sometimes emits.
        """
        md_content_pages = []
        for page_chunk in page_chunks:
            page_text = page_chunk.get("text", "")

            # identify sections manually using the TOC, to minimize parsing errors
            page_text = re.sub(r"#+ \*\*(.*?)\*\*", r"\1", page_text)
            for entry_level, entry_content, _ in page_chunk.get("toc_items", []):
                header_prefix = "#" * entry_level
                header_content = rf"{header_prefix} {entry_content}"
                page_text = re.sub(re.escape(entry_content), header_content, page_text)
            md_content_pages.append(page_text)

        return md_content_pages

    def _get_pos_to_page_map(self, md_content_pages: list[str], *, page_separator: str = "") -> dict:
        """Build a ``{(start, end): page_number}`` map from per-page Markdown strings.

        Args:
            md_content_pages: Ordered list of Markdown strings, one per page.
            page_separator: String that will be inserted between pages in the
                final concatenated document (used to compute correct offsets).
        """
        pos2page_map, char_position_start = {}, 0
        for page_number, page_content in enumerate(md_content_pages, start=1):
            char_position_end = char_position_start + len(page_content)
            pos2page_map[(char_position_start, char_position_end)] = page_number
            char_position_start = char_position_end + len(page_separator)

        return pos2page_map

    def _get_pos_to_section_map(self, document_toc: list[tuple[int, str, int]], md_content: str) -> dict:
        """Build a ``{(start, end): (level, title)}`` map from TOC entries and Markdown content.

        Searches for each TOC title inside *md_content* to determine where the
        section starts.  The end of a section is set to the start of the next
        sibling/ancestor section (same or higher level), or end-of-document if
        no such section exists.

        Args:
            document_toc: List of ``(level, title, page_number)`` tuples as
                returned by ``pymupdf.Document.get_toc()``.
            md_content: Full Markdown content of the document.
        """
        pos2section_map = {}
        search_from = 0  # advance after each match so repeated titles resolve to their own occurrence

        for i in range(len(document_toc)):
            entry_level, entry_content, _ = document_toc[i]

            # find the start position of this section's header, starting after the previous match
            match_pos = md_content.find(entry_content, search_from)
            if match_pos < 0:
                logger.warning(
                    "Could not locate TOC entry %r in document content — section will be excluded from the position map",
                    entry_content,
                )
                continue
            section_position_start = max(0, match_pos - entry_level - 1)
            search_from = match_pos + 1

            # find the next section at the same or higher level (shallower in hierarchy)
            for j in range(i + 1, len(document_toc)):
                other_entry_level, other_entry_content, _ = document_toc[j]

                # stop at the next section that's at same level or higher (smaller number = higher)
                if other_entry_level <= entry_level:
                    other_match_pos = md_content.find(other_entry_content, search_from)
                    if other_match_pos < 0:
                        section_position_end = len(md_content)
                    else:
                        section_position_end = max(0, other_match_pos - other_entry_level - 1)
                    break
            else:
                section_position_end = len(md_content)

            # ensure we close last section
            if i == len(document_toc) - 1:
                section_position_end = len(md_content)

            pos2section_map[(section_position_start, section_position_end)] = (entry_level, entry_content)

        return pos2section_map

    def _parse_without_toc(self, document: pymupdf.Document) -> tuple[str, list, dict, dict]:
        """Parse a document that has no embedded table of contents.

        Converts the whole document at once with page-separator markers, splits
        on those markers to reconstruct the page map, and derives a synthetic
        TOC from Markdown headings found in the output.

        Returns ``(md_content, synthetic_toc, pos2page_map, pos2section_map)``.
        """
        md_content = pymupdf4llm.to_markdown(
            document,
            page_chunks=False,
            page_separators=True,
            write_images=self.config.include_images,
            header=self.config.include_headers,
            footer=self.config.include_footers,
        )

        md_content = re.sub(r"(#+) \*\*(.*?)\*\*", r"\1 \2", md_content)  # clean-up headers
        pages_content = [
            page_content.strip()
            for page_content in re.split(r"--- end of page.*? ---", md_content)
            if page_content.strip()
        ]
        md_content = re.sub(r"\n--- end of page.*? ---", "", md_content)  # clean-up end-of-page markers

        pos2page_map = self._get_pos_to_page_map(pages_content)
        synthetic_toc = self._generate_synthetic_toc(md_content, pages_content)
        pos2section_map = self._get_pos_to_section_map(synthetic_toc, md_content)
        return md_content, synthetic_toc, pos2page_map, pos2section_map

    def _generate_synthetic_toc(self, md_content: str, pages_content: list[str]) -> list:
        """Build a surrogate TOC from Markdown headings for documents without an embedded one.

        Returns a list of ``[level, title, page_number]`` entries in document
        order.  The page number is determined by searching for the heading text
        in the per-page content; entries whose page cannot be located are assigned
        ``-1`` with a warning.
        """
        document_headers = re.findall(r"(#+)\s(.+)", md_content)

        synthetic_toc = []
        for entry_level_markers, entry_content in document_headers:
            level = len(entry_level_markers)
            for page_number, page_content in enumerate(pages_content, start=1):
                if entry_content.strip() in page_content:
                    break
            else:
                logger.warning("Unable to identify page number for synthetic ToC entry %s", entry_content)
                page_number = -1
            synthetic_toc.append([level, entry_content, page_number])

        return synthetic_toc
