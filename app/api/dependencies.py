from __future__ import annotations

from fastapi import Request

from app.core.config import settings
from app.image_search.service import ImageSearchService
from app.query_understanding.service import QueryUnderstandingService
from app.query_understanding_parallel.service import (
    ParallelQueryUnderstandingService,
)
from app.reranking.orchestrator import RerankOrchestrator
from app.reranking.protocol import Reranker
from app.retrieval.dataset_registry import DatasetRegistry
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.visual.qdrant_index import QdrantIndex
from app.state.repository import QueryStateRepository
from app.workflow.router import WorkflowRouter


def get_settings():
    return settings


def get_query_repository(request: Request) -> QueryStateRepository:
    repo = getattr(request.app.state, "query_repository", None)
    if repo is None:
        repo = QueryStateRepository()
        request.app.state.query_repository = repo
    return repo


def get_query_understanding_service(
    request: Request,
) -> QueryUnderstandingService:
    service = getattr(request.app.state, "query_understanding_service", None)
    if service is None:
        openai_client = getattr(request.app.state, "openai_client", None)
        service_class = (
            ParallelQueryUnderstandingService
            if settings.QUERY_UNDERSTANDING_MODE == "parallel"
            else QueryUnderstandingService
        )
        service = service_class(client=openai_client)
        request.app.state.query_understanding_service = service
    return service


def get_es_index(request: Request) -> ElasticsearchIndex:
    es = getattr(request.app.state, "es_index", None)
    if es is None:
        es = ElasticsearchIndex()
        request.app.state.es_index = es
    return es


def get_qdrant_index(request: Request) -> QdrantIndex:
    qdrant = getattr(request.app.state, "qdrant_index", None)
    if qdrant is None:
        qdrant = QdrantIndex()
        request.app.state.qdrant_index = qdrant
    return qdrant


def get_dataset_registry(request: Request) -> DatasetRegistry:
    registry = getattr(request.app.state, "dataset_registry", None)
    if registry is None:
        registry = DatasetRegistry(
            http_client=getattr(request.app.state, "http_client", None)
        )
        request.app.state.dataset_registry = registry
    return registry


def get_reranker(request: Request) -> Reranker:
    """Build or retrieve the configured Reranker orchestrator."""
    openai_client = getattr(request.app.state, "openai_client", None)
    return RerankOrchestrator(client=openai_client)


def get_workflow_router(request: Request) -> WorkflowRouter:
    """Build a request-scoped workflow using the app's shared DB and Model clients."""
    openai_client = getattr(request.app.state, "openai_client", None)
    return WorkflowRouter(
        es_index=get_es_index(request),
        qdrant_index=get_qdrant_index(request),
        dataset_registry=get_dataset_registry(request),
        openai_client=openai_client,
        http_client=getattr(request.app.state, "http_client", None),
        reranker=get_reranker(request),
    )


def get_image_search_service(request: Request) -> ImageSearchService:
    """Build or retrieve request-scoped ImageSearchService reusing shared registry."""
    return ImageSearchService(
        dataset_registry=get_dataset_registry(request),
        es_index=get_es_index(request),
        qdrant_index=get_qdrant_index(request),
        http_client=getattr(request.app.state, "http_client", None),
    )
