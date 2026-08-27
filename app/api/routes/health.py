import asyncio
import time

import httpx
from fastapi import APIRouter, Request

from app.core.config import settings
from app.domain.query import Language
from app.retrieval.dataset_registry import DatasetRegistry
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.visual.qdrant_index import QdrantIndex

router = APIRouter()


@router.get("/health")
async def health_check():
    """Basic lightweight liveness check (does not block on DB connectivity)."""
    return {"status": "ok"}


@router.get("/health/db")
async def db_health_check(request: Request):
    """Readiness for configured retrieval and model dependencies."""
    registry: DatasetRegistry | None = getattr(
        request.app.state, "dataset_registry", None
    )
    qdrant: QdrantIndex = getattr(request.app.state, "qdrant_index", None) or QdrantIndex()
    es: ElasticsearchIndex = getattr(request.app.state, "es_index", None) or ElasticsearchIndex()

    async def probe(name: str, check):
        started_at = time.perf_counter()
        try:
            result = await check()
        except Exception as exc:  # noqa: BLE001
            result = {"status": "unhealthy", "detail": str(exc)}
        result["latency_ms"] = round((time.perf_counter() - started_at) * 1000, 1)
        result["service"] = name
        return result

    async def disabled(name: str, detail: str) -> dict:
        return {
            "service": name,
            "status": "disabled",
            "detail": detail,
            "latency_ms": 0.0,
        }

    async def check_embedding() -> dict:
        embed_base_url = settings.EMBED_BASE_URL
        if not embed_base_url:
            return await disabled("embedding", "EMBED_BASE_URL is not configured")
        shared_client: httpx.AsyncClient | None = getattr(
            request.app.state, "http_client", None
        )

        async def send_health_request(client: httpx.AsyncClient) -> dict:
            response = await client.get(
                f"{embed_base_url.rstrip('/')}/health",
                timeout=settings.EMBED_REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return {"status": "healthy", "connected": True}

        async def request_health() -> dict:
            if shared_client is not None:
                return await send_health_request(shared_client)
            headers = {}
            if settings.CF_ACCESS_CLIENT_ID:
                headers["CF-Access-Client-Id"] = settings.CF_ACCESS_CLIENT_ID
            if settings.CF_ACCESS_CLIENT_SECRET:
                headers["CF-Access-Client-Secret"] = settings.CF_ACCESS_CLIENT_SECRET
            async with httpx.AsyncClient(headers=headers or None) as client:
                return await send_health_request(client)

        return await probe("embedding", request_health)

    qdrant_check = (
        probe("qdrant", qdrant.check_health)
        if settings.QDRANT_URL and settings.QDRANT_RETRIEVAL_ENABLED
        else disabled("qdrant", "Qdrant retrieval is not configured")
    )
    es_check = (
        probe("elasticsearch", es.check_health)
        if settings.is_es_configured
        else disabled("elasticsearch", "Elasticsearch retrieval is not configured")
    )
    embedding_check = (
        check_embedding()
        if settings.QDRANT_URL and settings.QDRANT_RETRIEVAL_ENABLED
        else disabled("embedding", "Embedding is not required without Qdrant")
    )
    qdrant_status, es_status, embedding_status = await asyncio.gather(
        qdrant_check, es_check, embedding_check
    )

    async def check_dataset(language: Language) -> dict:
        dataset_es = registry.get_es(language) if registry else (
            es if language == "vi" else ElasticsearchIndex(index_name=settings.es_index_for(language))
        )
        dataset_qdrant = registry.get_qdrant(language) if registry else (
            qdrant if language == "vi" else QdrantIndex(collection_name=settings.qdrant_collection_for(language))
        )
        es_result, qdrant_result = await asyncio.gather(
            probe(f"elasticsearch:{settings.es_index_for(language)}", dataset_es.check_health)
            if settings.is_es_configured
            else disabled("elasticsearch", "Elasticsearch retrieval is not configured"),
            probe(f"qdrant:{settings.qdrant_collection_for(language)}", dataset_qdrant.check_health)
            if settings.QDRANT_URL and settings.QDRANT_RETRIEVAL_ENABLED
            else disabled("qdrant", "Qdrant retrieval is not configured"),
        )
        return {"elasticsearch": es_result, "qdrant": qdrant_result}

    # The legacy checks above already target the VI profile. Reuse them so a
    # readiness request does not send duplicate public DB probes.
    vi_dataset = {"elasticsearch": es_status, "qdrant": qdrant_status}
    en_dataset = await check_dataset("en")

    model_status = {
        "service": "model_provider",
        "status": (
            "configured"
            if settings.AZURE_FOUNDRY_ENDPOINT and settings.AZURE_FOUNDRY_API_KEY
            else "disabled"
        ),
        "detail": (
            settings.AZURE_FOUNDRY_DEPLOYMENT
            if settings.AZURE_FOUNDRY_ENDPOINT and settings.AZURE_FOUNDRY_API_KEY
            else "QA, query understanding and LLM reranking are unavailable"
        ),
        "latency_ms": 0.0,
    }

    retrieval_statuses = [qdrant_status, es_status]
    has_healthy_retrieval = any(
        item.get("status") == "healthy" for item in retrieval_statuses
    )
    configured_dependencies = [
        item
        for item in (qdrant_status, es_status, embedding_status)
        if item.get("status") != "disabled"
    ]
    dependencies_healthy = all(
        item.get("status") in {"healthy", "configured"}
        for item in configured_dependencies
    )
    model_ready = model_status["status"] == "configured"
    is_all_healthy = has_healthy_retrieval and dependencies_healthy and model_ready

    return {
        "status": "ok" if is_all_healthy else "degraded",
        "databases": {
            "qdrant": qdrant_status,
            "elasticsearch": es_status,
            "embedding": embedding_status,
            "model_provider": model_status,
        },
        "datasets": {"vi": vi_dataset, "en": en_dataset},
    }


@router.get("/health/metrics")
async def request_metrics(request: Request):
    """Small in-process operational signal for the single-process MVP."""
    metrics = getattr(
        request.app.state,
        "request_metrics",
        {"requests": 0, "errors": 0, "total_latency_ms": 0.0},
    )
    requests = metrics["requests"]
    return {
        "requests": requests,
        "errors": metrics["errors"],
        "average_latency_ms": round(metrics["total_latency_ms"] / requests, 1)
        if requests
        else 0.0,
    }
