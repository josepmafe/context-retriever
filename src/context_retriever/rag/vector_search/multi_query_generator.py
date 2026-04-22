from typing import TYPE_CHECKING

from langchain_core.prompts import PromptTemplate

from .._shared.content_generator import BaseContentGenerator
from .._shared.observability import log_time, log_usage

if TYPE_CHECKING:
    from langchain_core.messages.ai import AIMessage


class MultiQueryGenerator(BaseContentGenerator):
    """LLM-based generator for multi-query retrieval.

    Given an original query, produces *n* semantically equivalent alternative
    phrasings to improve recall when querying the vector store.
    """

    _multi_query_prompt = PromptTemplate.from_template("""\
        Generate {n_queries} alternative queries that are semantically similar to the following query, but use \
        different wording and phrasing to improve recall when searching for relevant documents in a vector store.
                                                                              
        You must output only the alternative queries, without any additional text or formatting. \
        Each alternative query must be on a new line.
        
        Query: {query}
        Alternative queries:
    """)

    @log_time(msg="Generated alternative queries")
    def generate_alternative_queries(self, query: str, n_queries: int) -> list[str]:
        """Return *n_queries* alternative phrasings of *query*."""
        response = self._generate_alternative_queries(query, n_queries)
        return [alt_query.strip() for alt_query in response.content.split("\n") if alt_query.strip()]  # type: ignore

    @log_usage
    def _generate_alternative_queries(self, query: str, n_queries: int) -> "AIMessage":
        """Generate alternative queries from the original query using the multi-query model."""
        chain = self._multi_query_prompt | self.chat_model
        return chain.invoke({"query": query, "n_queries": n_queries})
