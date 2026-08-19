from fastapi.testclient import TestClient
from app.main import app


import pytest


@pytest.fixture
def test_client():
    return TestClient(app)
