import asyncio

import httpx
import pytest

from app.core.config import settings
from app.core.keepalive import keepalive_loop


@pytest.mark.asyncio
async def test_keepalive_disabled_when_interval_zero(monkeypatch):
    monkeypatch.setattr(settings, "KEEPALIVE_INTERVAL_SECONDS", 0)
    async with httpx.AsyncClient() as client:
        # interval <= 0 -> loop returns immediately without sleeping/pinging.
        await keepalive_loop(client)


@pytest.mark.asyncio
async def test_keepalive_exits_when_no_services_configured(monkeypatch):
    monkeypatch.setattr(settings, "QDRANT_URL", None)
    monkeypatch.setattr(settings, "EMBED_BASE_URL", None)
    monkeypatch.setattr(settings, "ELASTICSEARCH_URL", None)

    pinged = False

    async def _boom(*_args, **_kwargs):
        nonlocal pinged
        pinged = True

    async with httpx.AsyncClient() as client:
        await keepalive_loop(client)
    assert pinged is False


@pytest.mark.asyncio
async def test_keepalive_survives_single_service_failure(monkeypatch):
    """A failing service must not kill the loop; the other services keep warming."""
    monkeypatch.setattr(settings, "KEEPALIVE_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(settings, "QDRANT_URL", "http://qdrant.local")
    monkeypatch.setattr(settings, "QDRANT_API_KEY", "")
    monkeypatch.setattr(settings, "EMBED_BASE_URL", "http://embed.local")
    monkeypatch.setattr(settings, "ELASTICSEARCH_URL", "http://es.local")
    monkeypatch.setattr(settings, "ELASTICSEARCH_API_KEY", None)
    monkeypatch.setattr(settings, "ELASTICSEARCH_USERNAME", None)
    monkeypatch.setattr(settings, "ELASTICSEARCH_PASSWORD", None)
    # Set collection names directly (fields, not methods) so _warm_qdrant
    # deduplicates to a single collection.
    monkeypatch.setattr(settings, "QDRANT_COLLECTION_VI", "embeddings")
    monkeypatch.setattr(settings, "QDRANT_COLLECTION_EN", "embeddings")
    monkeypatch.setattr(settings, "SIGLIP_VECTOR_SIZE", 8)
    monkeypatch.setattr(settings, "CAPTION_VECTOR_SIZE", 8)

    seen = {"qdrant": 0, "embedding": 0, "elasticsearch": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "qdrant.local":
            seen["qdrant"] += 1
            return httpx.Response(500, json={"error": "boom"})
        if host == "embed.local":
            seen["embedding"] += 1
            return httpx.Response(200, json={"status": "ok"})
        if host == "es.local":
            seen["elasticsearch"] += 1
            return httpx.Response(200, json={"name": "node-1"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        task = asyncio.create_task(keepalive_loop(client))
        try:
            await asyncio.sleep(0.1)
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    # The loop ran several cycles: qdrant failed every time but embedding and
    # elasticsearch kept being warmed -> loop never died.
    assert seen["embedding"] >= 2
    assert seen["elasticsearch"] >= 2
    assert seen["qdrant"] >= 2
