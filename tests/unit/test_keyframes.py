import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_get_keyframe_detail(client):
    res = client.get("/api/v1/keyframes/L01_V001/1500")
    assert res.status_code == 200
    data = res.json()
    assert data["video_id"] == "L01_V001"
    assert data["frame_id"] == 1500
    assert data["keyframe_id"] == "L01_V001/1500"
    assert "timestamp" in data


def test_get_keyframe_neighbors(client):
    res = client.get(
        "/api/v1/keyframes/L01_V001/1500/neighbors?before=3&after=3&frame_step=10"
    )
    assert res.status_code == 200
    data = res.json()
    assert data["current"]["frame_id"] == 1500
    assert len(data["before"]) == 3
    assert len(data["after"]) == 3
    assert data["before"][-1]["frame_id"] == 1490
    assert data["after"][0]["frame_id"] == 1510
