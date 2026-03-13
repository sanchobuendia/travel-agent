"""
utils/cache.py — Cache semântico simples em memória.
Em produção, substituir por Redis + embeddings para cache semântico real.
"""

import hashlib
import time
import os
from typing import Any
from utils.logger import get_logger

logger = get_logger("Cache")


class SimpleSemanticCache:
    """
    Cache em memória com TTL.
    
    Em produção: usar RedisSemanticCache do LangChain com embeddings
    para capturar queries semanticamente similares (não apenas iguais).
    """

    def __init__(self, ttl_seconds: int | None = None):
        self.ttl = ttl_seconds or int(os.getenv("CACHE_TTL_SECONDS", 300))
        self._store: dict[str, tuple[Any, float]] = {}

    def _key(self, query: str) -> str:
        return hashlib.md5(query.strip().lower().encode()).hexdigest()

    def get(self, query: str) -> Any | None:
        key = self._key(query)
        if key in self._store:
            value, timestamp = self._store[key]
            if time.time() - timestamp < self.ttl:
                logger.info(f"Cache HIT para query: '{query[:50]}...'")
                return value
            else:
                del self._store[key]
        return None

    def set(self, query: str, value: Any) -> None:
        key = self._key(query)
        self._store[key] = (value, time.time())
        logger.debug(f"Cache SET para query: '{query[:50]}...'")

    def clear(self) -> None:
        self._store.clear()
        logger.info("Cache limpo.")


# Instância global compartilhada
weather_cache = SimpleSemanticCache()
rag_cache = SimpleSemanticCache(ttl_seconds=600)