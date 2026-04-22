import logging
from typing import TYPE_CHECKING

from langchain_core.prompts import PromptTemplate

from .._shared.content_generator import BaseContentGenerator
from .._shared.observability import log_time, log_usage

if TYPE_CHECKING:
    from langchain_core.messages.ai import AIMessage


logger = logging.getLogger(__name__)


class AugmentedMetadataGenerator(BaseContentGenerator):
    """LLM-based generator for augmented chunk metadata (summaries and topics)."""

    _chunk_summarization_prompt = PromptTemplate.from_template("""\
        Generate a short summary of the following text chunk. As a document piece, the given input might seem out-of-context, \
        so make sure to capture the most relevant pieces of information it contains. 
                                                
        Be thorough, but concise. Use two or three sentences at most.
        
        Text chunk: {chunk}
    """)

    @log_time(msg="Generated chunk summary")
    def write_chunk_summary(self, chunk_text) -> str:
        """Generate a summary of the given chunk text"""
        response = self._write_chunk_summary(chunk_text)
        return response.content

    @log_usage
    def _write_chunk_summary(self, chunk_text: str) -> "AIMessage":
        chain = self._chunk_summarization_prompt | self.chat_model
        return chain.invoke({"chunk": chunk_text})

    @log_time(msg="Inferred chunk topics")
    def infer_chunk_topics(self, chunk_text: str) -> list[str] | None:
        """Infer the main topics covered in a given chunk of text. Placeholder implementation."""
        logger.warning("Topic generation is not implemented yet, returning an empty list")
        return None

    @log_usage
    def _infer_chunk_topics(self, chunk_text: str) -> "AIMessage":
        raise NotImplementedError("This feature is not implemented yet")
