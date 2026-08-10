from app.core.config import settings
from app.enhancement.service import EnhancementService
from app.query_understanding.service import QueryUnderstandingService
from app.state.repository import QueryStateRepository

_query_repository = QueryStateRepository()
_query_understanding_service = QueryUnderstandingService()
_enhancement_service = EnhancementService()


def get_settings():
    return settings


def get_query_repository() -> QueryStateRepository:
    return _query_repository


def get_query_understanding_service() -> QueryUnderstandingService:
    return _query_understanding_service


def get_enhancement_service() -> EnhancementService:
    return _enhancement_service
