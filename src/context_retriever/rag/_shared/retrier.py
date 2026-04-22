import functools
import logging
import time
from collections.abc import Callable
from typing import Any


logger = logging.getLogger(__name__)


def retry(
    f=None,
    *,
    max_attempts: int | Callable[..., int] = 3,
    catch: tuple[type[Exception], ...] = (Exception,),
    base_delay: float = 1.0,
    backoff_factor: float = 2.0,
) -> Any:
    """Decorator that retries a function on specified exceptions with exponential backoff.

    Works as both a bare decorator (``@retry``) and a parameterised one
    (``@retry(max_attempts=5, catch=(ValueError,))``).

    The sleep between attempt *k* and *k+1* is ``base_delay * backoff_factor ** (k - 1)``,
    so with the defaults: 1 s, 2 s, 4 s, …

    Args:
        f: The function to wrap (supplied automatically when used as a bare decorator).
        max_attempts: Maximum number of attempts. Can be a plain integer or a callable
            that receives the same arguments as the decorated function and returns an
            integer — useful when the retry limit lives on an instance, e.g.
            ``lambda self, *_, **__: self.config.max_retries``.
        catch: Exception types that trigger a retry. Defaults to ``(Exception,)``.
        base_delay: Seconds to wait before the second attempt. Defaults to ``1.0``.
        backoff_factor: Multiplier applied to the delay after each failure. Defaults to ``2.0``.
    """
    if f is None:
        return functools.partial(
            retry, max_attempts=max_attempts, catch=catch, base_delay=base_delay, backoff_factor=backoff_factor
        )

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        n = max_attempts(*args, **kwargs) if callable(max_attempts) else max_attempts
        for attempt in range(1, n + 1):
            try:
                return f(*args, **kwargs)
            except catch as exc:
                if attempt == n:
                    raise

                delay = base_delay * backoff_factor ** (attempt - 1)
                logger.warning(
                    "Attempt %d/%d for %r raised %s: %s – retrying in %.1f s",
                    attempt,
                    n,
                    f.__name__,
                    type(exc).__name__,
                    exc,
                    delay,
                )
                time.sleep(delay)

    return wrapper
