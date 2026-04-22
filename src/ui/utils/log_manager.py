import logging
from contextlib import contextmanager


@contextmanager
def _suppres_logs(min_level=logging.ERROR, logger_names: list[str] | None = None):
    if logger_names is None:
        logger_names = ["context_retriever"]

    name2level_cache = {}
    for name in logger_names:
        logger = logging.getLogger(name)
        name2level_cache[name] = logger.level
        logger.setLevel(min_level)

    try:
        yield
    finally:
        for name, level in name2level_cache.items():
            logging.getLogger(name).setLevel(level)
