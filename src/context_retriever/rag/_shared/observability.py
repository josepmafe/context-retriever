import functools
import logging
import time
from typing import Any

from cohere import EmbeddingsFloatsEmbedResponse, V2RerankResponse
from langchain_core.messages.ai import AIMessage
from openai.types.create_embedding_response import CreateEmbeddingResponse


logger = logging.getLogger(__name__)


def log_usage(f=None, *, level: int = logging.INFO) -> Any:
    """Decorator that logs LLM token-usage metadata after each call.

    Works as both a bare decorator (``@log_usage``) and a parameterised one
    (``@log_usage(level=logging.DEBUG)``).

    Args:
        f: The function to wrap (supplied automatically when used as a bare decorator).
        level: Logging level for the usage message.
    """
    if f is None:
        return functools.partial(log_usage, level=level)

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        response: Any = f(*args, **kwargs)

        log_flag = True
        model_type: str = "unknown type"
        usage: Any = {}
        extra: dict[str, Any] = {}
        if isinstance(response, AIMessage):
            f_name = f.__name__
            model_type = "reranking" if "rerank" in f_name else "chat"
            usage = response.usage_metadata
            extra = {
                "model_provider": response.response_metadata["model_provider"],
                "model_name": response.response_metadata["model_name"],
                "response_id": response.id,
                "caller_name": f_name,
            }
        elif isinstance(response, CreateEmbeddingResponse):
            model_type = "embeddings"
            usage = response.usage
            extra = {
                "model_provider": "openai",
                "model_name": response.model,
                "caller_name": f.__name__,
            }
        elif isinstance(response, EmbeddingsFloatsEmbedResponse):
            model_type = "embeddings"
            usage = response.meta
            extra = {
                "model_provider": "cohere",
                "response_id": response.id,
                "caller_name": f.__name__,
            }
        elif isinstance(response, V2RerankResponse):
            model_type = "reranking"
            usage = response.meta
            extra = {
                "model_provider": "cohere",
                "response_id": response.id,
                "caller_name": f.__name__,
            }
        else:
            log_flag = False
            logger.warning("Unable to extract usage from %s in %r function call", type(response), f.__name__)

        if log_flag:
            logger.log(level, "Usage in %r function call (%s model): %s", f.__name__, model_type, usage, extra=extra)

        return response

    return wrapper


def log_time(f=None, *, msg: str | None = None, level: int = logging.INFO) -> Any:
    """Decorator that logs the wall-clock execution time of a function.

    Works as both a bare decorator (``@log_time``) and a parameterised one
    (``@log_time(msg="Parsed document")``).

    Args:
        f: The function to wrap (supplied automatically when used as a bare decorator).
        msg: Custom log message prefix.  Defaults to ``'<function_name>' executed``.
        level: Logging level for the timing message.
    """
    if f is None:
        return functools.partial(log_time, msg=msg, level=level)

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        res = f(*args, **kwargs)
        ellapsed_time = time.perf_counter() - start_time

        message = msg or f"{f.__name__!r} executed"
        logger.log(level, "%s in %.2f seconds", message, ellapsed_time, stacklevel=1)
        return res

    return wrapper
