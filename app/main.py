from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI

from app.api.routes import health, keyframes, queries, search, inspection

from app.api.routes import health, keyframes, queries, search, inspection

from app.api.routes import (
    fps,
    health,
    image_search,
    keyframes,
    queries,
    search,
    video_retrieval,
)
from app.api.routes import fps, health, keyframes, library, queries, search, video_retrieval
from app.core.config import settings
from app.core.exceptions import AICBaseException
from app.core.keepalive import keepalive_loop
from app.core.logging import logger
from app.retrieval.dataset_registry import DatasetRegistry
from app.state.repository import QueryStateRepository


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting AIC 2026 API in {settings.APP_ENV} mode")

    # 1. Cloudflare Access HTTP client for Qdrant and internal embedding services
    cf_headers: dict[str, str] = {}
    if settings.CF_ACCESS_CLIENT_ID:
        cf_headers["CF-Access-Client-Id"] = settings.CF_ACCESS_CLIENT_ID
    if settings.CF_ACCESS_CLIENT_SECRET:
        cf_headers["CF-Access-Client-Secret"] = settings.CF_ACCESS_CLIENT_SECRET

    # Qdrant / Tailscale / Cloudflare close idle keep-alive connections
    # after ~60-120 s.  A shorter keepalive_expiry ensures httpx discards
    # stale sockets before they cause a TCP RST on the next request.
    cf_http_client = httpx.AsyncClient(
        headers=cf_headers if cf_headers else None,
        verify=settings.QDRANT_VERIFY_SSL,
        timeout=15.0,
        limits=httpx.Limits(
            max_connections=20,
            max_keepalive_connections=5,
            keepalive_expiry=30,  # discard idle sockets before server does
        ),
    )
    app.state.cf_http_client = cf_http_client
    app.state.http_client = cf_http_client

    # 2. Clean HTTP client for external AI models (OpenAI, Azure AI Foundry) without Cloudflare Access credentials
    openai_http_client = httpx.AsyncClient(
        timeout=30.0,
    )
    app.state.openai_http_client = openai_http_client

    # 3. Create shared DB clients using cf_http_client
    dataset_registry = DatasetRegistry(http_client=cf_http_client)
    app.state.dataset_registry = dataset_registry
    # Backward-compatible aliases for existing integrations and tests.
    app.state.es_index = dataset_registry.get_es("vi")
    app.state.qdrant_index = dataset_registry.get_qdrant("vi")

    # 4. Azure AI Foundry exposes an OpenAI-compatible endpoint and is the
    # sole configured model provider for this application.
    openai_client = None
    model_provider = "unconfigured"
    if settings.AZURE_FOUNDRY_ENDPOINT and settings.AZURE_FOUNDRY_API_KEY:
        openai_client = AsyncOpenAI(
            base_url=settings.AZURE_FOUNDRY_ENDPOINT,
            api_key=settings.AZURE_FOUNDRY_API_KEY,
            http_client=openai_http_client,
        )
        model_provider = "azure_foundry"
    app.state.openai_client = openai_client

    qu_mode = (
        f"live:{model_provider}:{settings.AZURE_FOUNDRY_DEPLOYMENT}"
        if settings.QUERY_UNDERSTANDING_ENABLED and openai_client
        else ("disabled" if not settings.QUERY_UNDERSTANDING_ENABLED else "fallback")
    )
    logger.info(f"Query Understanding mode: {qu_mode}")

    # 5. SQLite state store: no separate service is required for the MVP.
    query_repository = QueryStateRepository()
    await query_repository.initialize()
    app.state.query_repository = query_repository
    app.state.request_metrics = {"requests": 0, "errors": 0, "total_latency_ms": 0.0}

    logger.info(
        f"Shared DB & Model clients initialized: ES={settings.ELASTICSEARCH_URL} "
        f"Qdrant={settings.QDRANT_URL or 'unconfigured'} "
        f"ModelProvider={model_provider} "
        f"State=sqlite:{settings.STATE_DATABASE_PATH}"
    )

    # 6. Background keepalive pings to prevent cold-start timeouts.
    keepalive_task: asyncio.Task | None = None
    if settings.KEEPALIVE_INTERVAL_SECONDS > 0:
        keepalive_task = asyncio.create_task(
            keepalive_loop(cf_http_client),
            name="keepalive",
        )

    yield

    # Clean shutdown
    if keepalive_task is not None:
        keepalive_task.cancel()
        try:
            await keepalive_task
        except asyncio.CancelledError:
            pass

    # Clean shutdown: close all connection pools
    if getattr(app.state, "query_repository", None):
        await app.state.query_repository.close()
    if getattr(app.state, "openai_client", None):
        await app.state.openai_client.close()
    if getattr(app.state, "openai_http_client", None):
        await app.state.openai_http_client.aclose()
    await app.state.dataset_registry.close()
    if getattr(app.state, "cf_http_client", None):
        await app.state.cf_http_client.aclose()
    logger.info("Shared database and model clients closed cleanly")


app = FastAPI(
    title="AIC 2026 Retrieval API",
    version="0.1.0",
    description="MVP Retrieval Pipeline for AIC 2026",
    lifespan=lifespan,
)


@app.middleware("http")
async def record_request_metrics(request: Request, call_next):
    started_at = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        metrics = getattr(request.app.state, "request_metrics", None)
        if metrics is not None:
            metrics["requests"] += 1
            metrics["total_latency_ms"] += (time.perf_counter() - started_at) * 1000
            if status_code >= 500:
                metrics["errors"] += 1


# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global Exception Handler for domain exceptions
@app.exception_handler(AICBaseException)
async def aic_exception_handler(request: Request, exc: AICBaseException):
    logger.error(f"Domain exception on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc), "error_type": exc.__class__.__name__},
    )


app.include_router(health.router)
app.include_router(health.router, prefix="/api/v1")
app.include_router(search.router, prefix="/api/v1")
app.include_router(queries.router, prefix="/api/v1")
app.include_router(keyframes.router, prefix="/api/v1")
app.include_router(library.router, prefix="/api/v1")
app.include_router(inspection.router, prefix="/api/v1/inspection")
app.include_router(video_retrieval.router, prefix="/api/v1")
app.include_router(fps.router, prefix="/api/v1")
app.include_router(image_search.router, prefix="/api/v1")
