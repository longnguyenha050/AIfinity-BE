import pytest

from app.api.dependencies import get_enhancement_service
from app.enhancement.mock import MockEnhancementService
from app.main import app


@pytest.fixture(autouse=True)
def mock_enhancement_service_for_offline_tests(request):
    if "live_enhancement" in request.keywords:
        yield
        return

    app.dependency_overrides[get_enhancement_service] = lambda: MockEnhancementService()
    try:
        yield
    finally:
        app.dependency_overrides.pop(get_enhancement_service, None)
