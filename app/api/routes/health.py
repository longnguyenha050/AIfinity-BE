import asyncio
import time

from fastapi import APIRouter, Request
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.visual.qdrant_index import QdrantIndex

router = APIRouter()


@router.get("/health")
async def health_check():
    """Basic lightweight liveness check (does not block on DB connectivity)."""
    return {"status": "ok"}


@router.get("/health/db")
async def db_health_check(request: Request):
    """Readiness and connectivity check for Qdrant and Elasticsearch vector & text databases.
    Uses shared clients from FastAPI lifespan to avoid connection pool leaks."""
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

    qdrant_status, es_status = await asyncio.gather(
        probe("qdrant", qdrant.check_health), probe("elasticsearch", es.check_health)
    )

    is_all_healthy = (
        qdrant_status.get("status") == "healthy"
        and es_status.get("status") == "healthy"
    )

    return {
        "status": "ok" if is_all_healthy else "degraded",
        "databases": {
            "qdrant": qdrant_status,
            "elasticsearch": es_status,
        },
    }


@router.get("/health/metrics")
async def request_metrics(request: Request):
    """Small in-process operational signal for the single-process MVP."""
    metrics = getattr(request.app.state, "request_metrics", {"requests": 0, "errors": 0, "total_latency_ms": 0.0})
    requests = metrics["requests"]
    return {
        "requests": requests,
        "errors": metrics["errors"],
        "average_latency_ms": round(metrics["total_latency_ms"] / requests, 1) if requests else 0.0,
    }
