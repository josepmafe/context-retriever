from __future__ import annotations

from typing import TYPE_CHECKING

from langchain.chat_models import init_chat_model

if TYPE_CHECKING:
    from langchain_core.runnables import Runnable
    from pydantic import SecretStr


class BaseContentGenerator:
    """Base class for all LLM-based content generators.

    Lazily constructs a :class:`~langchain.chat_models.BaseChatModel` on first
    access so that the API key is not required until the LLM is actually used.
    """

    def __init__(
        self,
        model_name: str,
        api_key: "SecretStr",
        model_provider: str | None = None,
        max_retries: int = 3,
        **llm_kwargs,
    ):
        """
        Args:
            model_name: LangChain model identifier (e.g. ``'gpt-4o'``).
            api_key: Provider API key used to authenticate requests.
            model_provider: Optional LangChain provider string (e.g. ``'openai'``).
                Inferred from *model_name* when omitted.
            max_retries: Number of attempts before giving up on a failed ``invoke``
                call.  Defaults to ``3``.  Set to ``1`` to disable retries.
            **llm_kwargs: Additional keyword arguments forwarded to
                :func:`~langchain.chat_models.init_chat_model`.
        """
        self.model_name = model_name
        self.model_provider = model_provider
        self.api_key = api_key
        self.max_retries = max_retries
        self.llm_kwargs = llm_kwargs
        self._chat_model: "Runnable | None" = None

    @property
    def chat_model(self) -> "Runnable":
        """The underlying LangChain chat model, initialised lazily on first access.

        When :attr:`max_retries` is greater than ``1`` the model is wrapped with
        :meth:`~langchain_core.runnables.Runnable.with_retry` so that transient
        errors (e.g. rate-limit responses) are retried automatically.
        """
        if self._chat_model is None:
            model = init_chat_model(
                model_provider=self.model_provider,
                model=self.model_name,
                api_key=self.api_key.get_secret_value(),
                **self.llm_kwargs,
            )
            self._chat_model = model.with_retry(stop_after_attempt=self.max_retries) if self.max_retries > 1 else model

        assert self._chat_model is not None
        return self._chat_model
