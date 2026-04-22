from typing import TYPE_CHECKING

from langchain_core.prompts import PromptTemplate

from .base_reranker import BaseReRanker
from ...._shared.content_generator import BaseContentGenerator
from ...._shared.observability import log_usage

if TYPE_CHECKING:
    from langchain_core.messages.ai import AIMessage

    from ...config import VectorSearchConfig
    from ...model import RetrievedDocuments


class LLMReRanker(BaseReRanker, BaseContentGenerator):
    """LLM-based re-ranker that uses an instruction-following model to sort documents.

    Formats the retrieved documents and the query into a prompt, asks the LLM
    to output document IDs in descending relevance order, and reorders the
    original list accordingly.
    """

    _reranking_prompt = PromptTemplate.from_template("""
        # Your role
        You are a ranking assistant that evaluates the semantic relevance of retrieved documents with respect to a user query.

        # Your task
        Your goal is to re-rank the provided documents based on their relevance when answering the query, i.e., how useful they are. 
        To do so, follow the subsequent rules
        - Focus on semantic relevance to the query.
        - Prefer documents that directly answer the question or contain key supporting facts.
        - Penalize documents that are only loosely related or contain mostly irrelevant information.
        - Ignore stylistic quality; rank purely based on informational relevance.
        - Use the entire document content when evaluating relevance.

        # Input format
        Query:
        {query}

        Documents:
        {documents}

        # Input rules                                                                       
        Each document is passed as 
        - document_id
        ```text
        document content
        ``` 
                                                                                    
        # Output Rules:
        - Return only document IDs, one in each line, ordered by relevance in descending order
        - Do not omit any document.
    """)

    def __init__(self, config: "VectorSearchConfig"):
        self.config = config
        super().__init__(
            model_provider=config.reranking.model_provider,
            model_name=config.reranking.model_name,
            api_key=config.reranking.provider_api_key,
            temperature=config.reranking.model_temperature,
            max_retries=config.reranking.max_retries,
        )

    def rerank(self, query: str, docs: "RetrievedDocuments") -> "RetrievedDocuments":
        """Re-rank *docs* by relevance to *query* using an LLM prompt."""
        response = self._rerank_retrieved_docs(query, docs)
        id_to_ranking_map = {doc_id.strip(): idx for idx, doc_id in enumerate(response.content.split("\n"))}
        return sorted(docs, key=lambda doc: id_to_ranking_map.get(doc.id, len(docs)))

    @log_usage
    def _rerank_retrieved_docs(self, query: str, retrieved_docs: "RetrievedDocuments") -> "AIMessage":
        chain = self._reranking_prompt | self.chat_model
        formatted_documents = "\n- ".join(
            f"{document.id}\n```text\n{document.text}\n```" for document in retrieved_docs
        )
        return chain.invoke({"query": query, "documents": formatted_documents})
