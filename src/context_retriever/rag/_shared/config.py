import functools
import logging
import os

import dotenv

from langchain.chat_models import init_chat_model
from pydantic import SecretStr
from pydantic_settings import BaseSettings


logger = logging.getLogger(__name__)


class CommonConfig(BaseSettings):
    """Shared base for all RAG configuration classes.

    Provides helpers for resolving provider API keys from environment variables
    and validating that the required LangChain provider package is installed.
    """

    @staticmethod
    def _validate_chat_model_provider(model_provider_name: str, model_name: str):
        """Check that the LangChain integration package for *model_provider_name* is installed.

        Raises:
            ImportError: If the provider package (``langchain-<provider>``) is missing.
        """
        try:
            init_chat_model(model=model_name, model_provider=model_provider_name)
        except ImportError:
            raise ImportError(
                f"Missing dependency for provider {model_provider_name!r}. "
                f"You can install it with `uv add langchain-{model_provider_name}`"
            )

    @classmethod
    def _get_api_key_for_provider(cls, provider: str) -> SecretStr:
        """Return the API key for *provider* from environment variables.

        Looks up the key using the config's env-prefix first
        (``<PREFIX><PROVIDER>_API_KEY``), then falls back to the generic name
        (``<PROVIDER>_API_KEY``).  The ``.env`` file is loaded if not already done.

        Raises:
            ValueError: If neither environment variable is set.
        """
        cls._ensure_dotenv()

        fallback_api_key_env_var_name = f"{provider}_api_key".upper()
        api_key_env_var_name = f"{cls.model_config.get('env_prefix')}{fallback_api_key_env_var_name}".upper()
        api_key = cls._getenv_with_fallback(api_key_env_var_name, fallback_api_key_env_var_name)
        if api_key is not None:
            return SecretStr(api_key)

        raise ValueError(f"API key for {provider} not found in environment variables")

    @staticmethod
    @functools.lru_cache
    def _ensure_dotenv() -> bool:
        """Ensure the ``.env`` file is loaded"""
        return dotenv.load_dotenv()

    @staticmethod
    def _getenv_with_fallback(key: str, fallback_key: str) -> str | None:
        """Get the value of an environment variable, with a fallback to another environment variable"""
        value = os.getenv(key)
        if value is not None:
            logger.debug(f"Using value from environment variable {key!r}")
            return value

        fallback_value = os.getenv(fallback_key)
        if fallback_value is not None:
            logger.debug(f"Using value from fallback environment variable {fallback_key!r}")
            return fallback_value

        logger.warning(
            f"Neither environment variable {key!r} nor fallback environment variable {fallback_key!r} is set"
        )
