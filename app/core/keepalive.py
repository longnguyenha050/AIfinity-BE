"""Periodic background pings that keep Qdrant HNSW pages, the embedding
server, and Elasticsearch connections warm.

A simple health-check only keeps TCP alive.  The real cold-start cost comes
from Qdrant re-reading HNSW graph pages from disk after they are evicted
from the OS page cache.  This module runs a **real vector search** every N
seconds so those pages stay resident.
"""

from __future__ import annotations

import asyncio
import base64

import httpx
import numpy as np

from app.core.config import settings
from app.core.logging import logger


def _qdrant_headers() -> dict[str, str]:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if settings.QDRANT_API_KEY:
        headers["api-key"] = settings.QDRANT_API_KEY
    if settings.CF_ACCESS_CLIENT_ID:
        headers["CF-Access-Client-Id"] = settings.CF_ACCESS_CLIENT_ID
    if settings.CF_ACCESS_CLIENT_SECRET:
        headers["CF-Access-Client-Secret"] = settings.CF_ACCESS_CLIENT_SECRET
    return headers


async def _warm_qdrant(client: httpx.AsyncClient) -> None:
    """Run lightweight vector searches across all active collections and named
    vectors in parallel using `/points/search` to keep HNSW pages in OS cache.

    Executing all searches concurrently with `with_payload=False` keeps the
    entire warm cycle under ~100ms without blocking the keepalive loop.
    """
    url_base = settings.QDRANT_URL
    headers = _qdrant_headers()

    collections = [
        settings.qdrant_collection_for("vi"),
        settings.qdrant_collection_for("en"),
    ]
    # Deduplicate (vi/en may share the same collection)
    seen: set[str] = set()
    unique_collections: list[str] = []
    for col in collections:
        if col not in seen:
            seen.add(col)
            unique_collections.append(col)

    async def _search_one(col: str, using: str, dim: int) -> None:
        vec = (np.random.randn(dim).astype(np.float32) / 32.0).tolist()
        endpoint = f"{url_base}/collections/{col}/points/search"
        body = {
            "vector": {"name": using, "vector": vec},
            "limit": 10,
            "params": {"hnsw_ef": 64},
            "with_payload": False,
            "with_vector": False,
        }
        resp = await client.post(endpoint, json=body, headers=headers, timeout=10.0)
        resp.raise_for_status()

    tasks = [
        _search_one(col, using, dim)
        for col in unique_collections
        for using, dim in [
            ("siglip2", settings.SIGLIP_VECTOR_SIZE),
            ("caption", settings.CAPTION_VECTOR_SIZE),
        ]
    ]
    await asyncio.gather(*tasks, return_exceptions=False)


async def _warm_embedding(client: httpx.AsyncClient) -> None:
    """GET /health — keeps the embedding server process warm."""
    url = f"{settings.EMBED_BASE_URL.rstrip('/')}/health"
    resp = await client.get(url, timeout=5.0)
    resp.raise_for_status()


async def _warm_elasticsearch(client: httpx.AsyncClient) -> None:
    """GET / — keeps the ES connection pool alive."""
    url = settings.ELASTICSEARCH_URL.rstrip("/")
    headers: dict[str, str] = {}
    if settings.ELASTICSEARCH_API_KEY:
        headers["Authorization"] = f"ApiKey {settings.ELASTICSEARCH_API_KEY}"
    elif settings.ELASTICSEARCH_USERNAME:
        cred = base64.b64encode(
            f"{settings.ELASTICSEARCH_USERNAME}:{settings.ELASTICSEARCH_PASSWORD or ''}".encode()
        ).decode()
        headers["Authorization"] = f"Basic {cred}"
    resp = await client.get(url, headers=headers, timeout=5.0)
    resp.raise_for_status()


async def keepalive_loop(
    client: httpx.AsyncClient,
    interval: float | None = None,
) -> None:
    """Run forever, warming all configured services every *interval* seconds.

    Launched as a background ``asyncio.Task`` during app lifespan.  Catches
    and logs all errors so a single flaky service never kills the loop.
    """
    interval = interval or settings.KEEPALIVE_INTERVAL_SECONDS
    if interval <= 0:
        logger.info("Keepalive disabled (interval={})", interval)
        return

    services: list[tuple[str, bool, object]] = [
        ("qdrant", bool(settings.QDRANT_URL), _warm_qdrant),
        ("embedding", bool(settings.EMBED_BASE_URL), _warm_embedding),
        ("elasticsearch", bool(settings.ELASTICSEARCH_URL), _warm_elasticsearch),
    ]
    active = [(name, fn) for name, enabled, fn in services if enabled]

    if not active:
        logger.info("Keepalive: no services configured, exiting loop")
        return

    names = ", ".join(n for n, _ in active)
    logger.info("Keepalive started: warming [{}] every {:.0f}s", names, interval)

    while True:
        await asyncio.sleep(interval)
        for name, fn in active:
            try:
                await fn(client)
                logger.debug("Keepalive warm OK: {}", name)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Keepalive warm failed: {} — {}", name, exc)
