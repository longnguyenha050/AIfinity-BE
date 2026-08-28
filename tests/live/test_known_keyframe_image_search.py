from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import settings
from app.image_search.input_image import validate_and_normalize_image
from app.image_search.schemas import ImageSearchOptions
from app.image_search.service import ImageSearchService
from app.retrieval.visual.encoder import RemoteSiglipEncoder
from app.retrieval.visual.qdrant_index import QdrantIndex


@pytest.mark.live_retrieval
@pytest.mark.asyncio
async def test_known_keyframe_image_search_reaches_top1():
    """Live smoke test: Querying an exact indexed keyframe must yield itself as Top-1."""
    if not settings.EMBED_BASE_URL or not settings.QDRANT_URL:
        pytest.skip("EMBED_BASE_URL and QDRANT_URL are required for this live test")

    keyframe_path = Path("data/keyframe_compressed_webp/Keyframes_L30/keyframes/L30_V096/084.webp")
    if not keyframe_path.exists():
        pytest.skip(f"Sample keyframe file not found: {keyframe_path}")

    raw_bytes = keyframe_path.read_bytes()
    normalized = validate_and_normalize_image(raw_bytes, "image/webp")

    encoder = RemoteSiglipEncoder(base_url=settings.EMBED_BASE_URL)
    qdrant = QdrantIndex()

    service = ImageSearchService(
        encoder=encoder,
        qdrant_index=qdrant,
    )

    options = ImageSearchOptions(
        language="vi",
        visual_top_k=10,
        result_top_k=5,
    )

    result = await service.search(normalized, options)

    assert len(result.results) >= 1
    top1 = result.results[0]

    # Verify Top-1 matches the exact queried keyframe
    assert top1.video_id == "L30_V096"
    assert top1.keyframe_index == 84 or top1.frame_id == 2205
    assert top1.score > 0.90
