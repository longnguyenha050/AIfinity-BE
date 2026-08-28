from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_es_index, get_qdrant_index
from app.core.config import settings
from app.keyframes import remote_store
from app.keyframes.local_store import resolve_local_keyframe
from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


# ---------------------------------------------------------------------------
# Local Keyframe Resolver Unit Tests
# ---------------------------------------------------------------------------


def test_resolve_local_keyframe_standard_batch(tmp_path):
    video_dir = tmp_path / "Keyframes_L21" / "keyframes" / "L21_V001"
    video_dir.mkdir(parents=True)
    frame_file = video_dir / "001.webp"
    frame_file.write_bytes(b"dummy_webp_content")

    resolved = resolve_local_keyframe("L21_V001", 1, local_root=tmp_path)
    assert resolved == frame_file
    assert resolved.is_file()


def test_resolve_local_keyframe_split_batch_l26(tmp_path):
    # L26_V105 belongs to Keyframes_L26_b (100-199)
    video_dir = tmp_path / "Keyframes_L26_b" / "keyframes" / "L26_V105"
    video_dir.mkdir(parents=True)
    frame_file = video_dir / "007.webp"
    frame_file.write_bytes(b"dummy_webp_content")

    resolved = resolve_local_keyframe("L26_V105", 7, local_root=tmp_path)
    assert resolved == frame_file

    # L26_V005 belongs to Keyframes_L26_a (0-99)
    video_dir_a = tmp_path / "Keyframes_L26_a" / "keyframes" / "L26_V005"
    video_dir_a.mkdir(parents=True)
    frame_file_a = video_dir_a / "012.webp"
    frame_file_a.write_bytes(b"dummy_webp_content")

    resolved_a = resolve_local_keyframe("L26_V005", 12, local_root=tmp_path)
    assert resolved_a == frame_file_a

    # Search indexes may use split aliases (L26a_V005), while local folders
    # retain the canonical L26_V005 name.
    resolved_alias = resolve_local_keyframe("L26a_V005", 12, local_root=tmp_path)
    assert resolved_alias == frame_file_a


def test_resolve_local_keyframe_relative_path(tmp_path):
    video_dir = tmp_path / "Keyframes_L22" / "keyframes" / "L22_V003"
    video_dir.mkdir(parents=True)
    frame_file = video_dir / "042.webp"
    frame_file.write_bytes(b"dummy_webp_content")

    resolved = resolve_local_keyframe(
        relative_path="L22_V003/042.jpg", local_root=tmp_path
    )
    assert resolved == frame_file


def test_resolve_local_keyframe_path_traversal_defense(tmp_path):
    # Traversal in video_id
    assert resolve_local_keyframe("../../etc/passwd", 1, local_root=tmp_path) is None
    # Traversal in relative_path
    assert (
        resolve_local_keyframe(relative_path="../../../secret.txt", local_root=tmp_path)
        is None
    )
    # Invalid video_id format
    assert resolve_local_keyframe("INVALID_VID", 1, local_root=tmp_path) is None
    # Negative frame_id
    assert resolve_local_keyframe("L21_V001", -5, local_root=tmp_path) is None


def test_resolve_local_keyframe_not_found(tmp_path):
    resolved = resolve_local_keyframe("L21_V001", 999, local_root=tmp_path)
    assert resolved is None


# ---------------------------------------------------------------------------
# API Route Tests (Local Keyframe Serving & Detail)
# ---------------------------------------------------------------------------


def test_get_keyframe_image_local_serve_success(client, tmp_path):
    video_dir = tmp_path / "Keyframes_L21" / "keyframes" / "L21_V001"
    video_dir.mkdir(parents=True)
    frame_file = video_dir / "001.webp"
    frame_file.write_bytes(b"RIFF....WEBPVP8")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "KEYFRAME_SERVE_LOCAL", True)
        mp.setattr(settings, "KEYFRAME_LOCAL_ROOT", str(tmp_path))

        # frame_id is the source-video frame; local keyframe filenames are
        # addressed only through the explicit ordinal keyframe_index.
        res = client.get(
            "/api/v1/keyframes/L21_V001/1/image?keyframe_index=1"
        )
        assert res.status_code == 200
        assert res.headers["content-type"] == "image/webp"
        assert res.headers["cache-control"] == "no-store, max-age=0"
        assert res.content == b"RIFF....WEBPVP8"


def test_get_keyframe_image_local_serve_not_found_returns_404(client, tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "KEYFRAME_SERVE_LOCAL", True)
        mp.setattr(settings, "KEYFRAME_LOCAL_ROOT", str(tmp_path))
        # 404 is the contract when there is no local file AND no remote
        # fallback configured; with KEYFRAME_REMOTE_BASE set the image is
        # proxied instead (see app/keyframes/remote_store.py).
        mp.setattr(remote_store.remote_settings, "KEYFRAME_REMOTE_BASE", "")

        res = client.get("/api/v1/keyframes/L21_V001/999/image")
        assert res.status_code == 404
        data = res.json()
        assert "not found" in str(data).lower()
        assert data.get("video_id") == "L21_V001" or "L21_V001" in str(data)


def test_get_keyframe_detail_mock_mode(client):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "ES_RETRIEVAL_ENABLED", False)

        res = client.get("/api/v1/keyframes/L21_V001/15")
        assert res.status_code == 200
        data = res.json()
        assert data["video_id"] == "L21_V001"
        assert data["frame_id"] == 15
        assert data["image_url"] == "/api/v1/keyframes/L21_V001/15/image"


def test_get_keyframe_detail_with_elasticsearch_dependency(client):
    mock_es = AsyncMock()
    mock_payload = {
        "video_id": "L21_V001",
        "frame_id": 10,
        "full_keyframe_id": "L21_V001_010",
        "pts_time": 4.0,
        "watch_url": "https://youtube.com/watch?v=mock",
        "keyframe_index": 1,
    }
    mock_es.get_keyframe.return_value = mock_payload

    app.dependency_overrides[get_es_index] = lambda: mock_es

    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(settings, "ELASTICSEARCH_URL", "https://mock")
            mp.setattr(settings, "ES_RETRIEVAL_ENABLED", True)

            res = client.get("/api/v1/keyframes/L21_V001/10")
            assert res.status_code == 200
            data = res.json()
            assert data["video_id"] == "L21_V001"
            assert data["frame_id"] == 10
            assert data["timestamp"] == 4.0
            assert (
                data["image_url"]
                == "/api/v1/keyframes/L21_V001/10/image?keyframe_index=1"
            )
    finally:
        app.dependency_overrides.pop(get_es_index, None)


def test_get_keyframe_detail_elasticsearch_connection_error_returns_502(client):
    mock_es = AsyncMock()
    mock_es.get_keyframe.side_effect = RuntimeError("Elasticsearch connection failed")
    app.dependency_overrides[get_es_index] = lambda: mock_es

    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(settings, "ELASTICSEARCH_URL", "https://mock")
            mp.setattr(settings, "ES_RETRIEVAL_ENABLED", True)

            res = client.get("/api/v1/keyframes/L21_V001/10")

        assert res.status_code == 502
        assert "Elasticsearch service unavailable" in res.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_es_index, None)


def test_inspection_keyframe_detail_falls_back_to_video_metadata(client):
    mock_es = AsyncMock()
    mock_es.get_keyframe.return_value = None
    mock_es.get_video_metadata.return_value = {
        "video_id": "L21_V001",
        "watch_url": "https://youtube.com/watch?v=mock",
        "folder_id": "L21",
    }
    app.dependency_overrides[get_es_index] = lambda: mock_es

    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(settings, "ELASTICSEARCH_URL", "https://mock")
            mp.setattr(settings, "ES_RETRIEVAL_ENABLED", True)
            res = client.get(
                "/api/v1/keyframes/L21_V001/10877?allow_video_fallback=true"
            )

        assert res.status_code == 200
        data = res.json()
        assert data["frame_id"] == 10877
        assert data["watch_url"] == "https://youtube.com/watch?v=mock"
        assert data["metadata"]["exact_metadata_match"] is False
        assert data["metadata"]["metadata_status"] == "video_fallback"
    finally:
        app.dependency_overrides.pop(get_es_index, None)


@pytest.mark.asyncio
async def test_qdrant_keyframe_neighbors_sorting():
    from app.api.routes.keyframes import get_keyframe_neighbors

    mock_qdrant = AsyncMock()
    mock_qdrant.get_video_keyframes.return_value = [
        {
            "video_id": "L21_V001",
            "frame_id": 100,
            "keyframe_index": 10,
            "pts_time": 4.0,
        },
        {
            "video_id": "L21_V001",
            "frame_id": 200,
            "keyframe_index": 20,
            "pts_time": 8.0,
        },
        {
            "video_id": "L21_V001",
            "frame_id": 150,
            "keyframe_index": 15,
            "pts_time": 6.0,
        },
    ]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "EMBED_BASE_URL", "https://mock")
        mp.setattr(settings, "QDRANT_URL", "https://mock")

        res = await get_keyframe_neighbors(
            video_id="L21_V001", frame_id=150, before=1, after=1, qdrant=mock_qdrant
        )
        assert res.current.frame_id == 150
        assert res.current.keyframe_index == 15
        assert len(res.before) == 1
        assert res.before[0].frame_id == 100
        assert len(res.after) == 1
        assert res.after[0].frame_id == 200
