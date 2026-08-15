import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_get_keyframe_detail_not_found_returns_404(client):
    from unittest.mock import AsyncMock

    from app.api.routes.keyframes import qdrant_index
    from app.core.config import settings

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "SIGLIP_EMBED_BASE_URL", "https://mock")
        mp.setattr(settings, "QDRANT_URL", "https://mock")
        mp.setattr(qdrant_index, "get_keyframe", AsyncMock(return_value=None))

        res = client.get("/api/v1/keyframes/NON_EXISTENT_VIDEO/999999")
        assert res.status_code == 404
        assert "Keyframe not found" in res.json()["detail"]

def test_get_keyframe_detail_mock_mode(client):
    from unittest.mock import AsyncMock

    from app.api.routes.keyframes import qdrant_index

    mock_payload = {
        "video_id": "L01_V001",
        "frame_id": 1500,
        "full_keyframe_id": "L01_V001_1500",
        "pts_time": 60.0,
        "watch_url": "https://youtube.com/watch?v=mock",
        "keyframe_index": 15,
    }

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(qdrant_index, "get_keyframe", AsyncMock(return_value=mock_payload))
        res = client.get("/api/v1/keyframes/L01_V001/1500")
        assert res.status_code == 200
        data = res.json()
        assert data["video_id"] == "L01_V001"
        assert data["frame_id"] == 1500
        assert data["timestamp"] == 60.0
        assert data["watch_url"] == "https://youtube.com/watch?v=mock"
        assert data["image_url"] == "/api/v1/keyframes/L01_V001/1500/image"


def test_get_keyframe_image_extracts_pts_time_once(client, tmp_path):
    from unittest.mock import AsyncMock

    from app.api.routes import keyframes
    from app.core.config import settings

    payload = {
        "video_id": "L01_V001",
        "frame_id": 1500,
        "pts_time": 60.25,
        "watch_url": "https://youtube.com/watch?v=mock",
    }
    calls = []

    def fake_extract(watch_url, pts_time, output_path):
        calls.append((watch_url, pts_time))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"jpeg")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "QDRANT_URL", "https://mock")
        mp.setattr(settings, "KEYFRAME_CACHE_DIR", str(tmp_path))
        mp.setattr(keyframes.qdrant_index, "get_keyframe", AsyncMock(return_value=payload))
        mp.setattr(keyframes, "_extract_youtube_segment_frame_sync", fake_extract)

        first = client.get("/api/v1/keyframes/L01_V001/1500/image")
        second = client.get("/api/v1/keyframes/L01_V001/1500/image")

    assert first.status_code == 200
    assert first.content == b"jpeg"
    assert second.status_code == 200
    assert calls == [("https://youtube.com/watch?v=mock", 60.25)]


@pytest.mark.asyncio
async def test_segment_failure_uses_cached_video_fallback(tmp_path):
    from app.api.routes import keyframes
    from app.core.config import settings

    calls = []

    def fail_segment(*_):
        calls.append("segment")
        raise RuntimeError("seek unavailable")

    def extract_cached(*args):
        calls.append("cached")
        args[-1].parent.mkdir(parents=True, exist_ok=True)
        args[-1].write_bytes(b"jpeg")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "KEYFRAME_CACHE_DIR", str(tmp_path))
        mp.setattr(keyframes, "_extract_youtube_segment_frame_sync", fail_segment)
        mp.setattr(keyframes, "_extract_youtube_cached_video_frame_sync", extract_cached)
        await keyframes._get_or_extract_frame(
            {
                "video_id": "L01_V001",
                "frame_id": 1500,
                "pts_time": 60.25,
                "watch_url": "https://youtube.com/watch?v=mock",
            }
        )

    assert calls == ["segment", "cached"]


def test_keyframe_cache_removes_oldest_file(tmp_path):
    import os

    from app.api.routes.keyframes import _cleanup_cache_sync
    from app.core.config import settings

    old_file = tmp_path / "old.mp4"
    kept_file = tmp_path / "current.jpg"
    old_file.write_bytes(b"123456")
    kept_file.write_bytes(b"abcdef")
    os.utime(old_file, (1, 1))
    os.utime(kept_file, (2, 2))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "KEYFRAME_CACHE_MAX_BYTES", 6)
        _cleanup_cache_sync(tmp_path, {kept_file})

    assert not old_file.exists()
    assert kept_file.exists()

@pytest.mark.asyncio
async def test_qdrant_keyframe_neighbors_sorting():
    from unittest.mock import AsyncMock

    from app.api.routes.keyframes import get_keyframe_neighbors
    from app.core.config import settings

    mock_qdrant = AsyncMock()
    mock_qdrant.get_video_keyframes.return_value = [
        {"video_id": "V1", "frame_id": 100, "keyframe_index": 10, "pts_time": 4.0, "watch_url": "https://youtu.be/v1"},
        {"video_id": "V1", "frame_id": 200, "keyframe_index": 20, "pts_time": 8.0, "watch_url": "https://youtu.be/v1"},
        {"video_id": "V1", "frame_id": 150, "keyframe_index": 15, "pts_time": 6.0, "watch_url": "https://youtu.be/v1"},
    ]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "SIGLIP_EMBED_BASE_URL", "https://mock")
        mp.setattr(settings, "QDRANT_URL", "https://mock")
        mp.setattr("app.api.routes.keyframes.qdrant_index", mock_qdrant)

        res = await get_keyframe_neighbors(video_id="V1", frame_id=150, before=1, after=1)
        assert res.current.frame_id == 150
        assert res.current.keyframe_index == 15
        assert len(res.before) == 1
        assert res.before[0].frame_id == 100
        assert len(res.after) == 1
        assert res.after[0].frame_id == 200
