from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from app.core.config import settings
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.visual.engine import VisualEngine
from app.retrieval.visual.qdrant_index import QdrantIndex

# Live-schema nested objects matching extract-data-schema.md
LIVE_CAPTION_OBJ = {
    "scene": ["thành phố ven sông"],
    "actions": [],
    "relations": [],
    "unique_clues": ["logo HTV9"],
    "objects_list": ["thành phố", "sông"],
    "caption": "Cảnh thành phố ven sông với logo HTV9",
}

LIVE_OBJECT_OBJ = {
    "objects_list": ["car", "people"],
    "detections": [
        {
            "label": "car",
            "score": 0.473566,
            "bbox_xyxy": [587.89, 304.64, 733.55, 441.97],
        }
    ],
}

LIVE_OCR_OBJ = {
    "ocr": [
        {
            "text": "06:30:11",
            "confidence": 0.9583,
            "bbox": [1047, 93, 1132, 112],
            "text_id": 1,
        }
    ],
    "ocr_concat": "06:30:11",
    "num_texts": 1,
    "processing_time_sec": 1.277,
}


@pytest.mark.asyncio
async def test_cross_db_mget_visual_enrichment():
    """Contract test: VisualEngine enriches Qdrant candidates with Elasticsearch nested text extracts via _mget."""
    mock_qdrant = AsyncMock(spec=QdrantIndex)
    mock_qdrant.search.return_value = [
        {
            "_id": "550e8400-e29b-41d4-a716-446655440000",
            "point_id": "550e8400-e29b-41d4-a716-446655440000",
            "video_id": "L01_V001",
            "frame_id": 100,
            "keyframe_id": "L01_V001_100",
            "full_keyframe_id": "L01_V001_100",
            "pts_time": 4.0,
            "score": 0.92,
            "rank": 1,
            "image_path": "L01_V001/100.jpg",
        }
    ]

    mock_es = AsyncMock(spec=ElasticsearchIndex)
    mock_es.mget_extracts.return_value = {
        "550e8400-e29b-41d4-a716-446655440000": {
            "caption": LIVE_CAPTION_OBJ,
            "object": LIVE_OBJECT_OBJ,
            "ocr": LIVE_OCR_OBJ,
            "full_keyframe_id": "L01_V001_100",
        }
    }

    mock_encoder = AsyncMock()
    mock_encoder.encode_text.return_value = np.zeros((1152,), dtype=np.float32)

    with (
        patch.object(settings, "QDRANT_URL", "http://localhost:6333"),
        patch.object(settings, "QDRANT_RETRIEVAL_ENABLED", True),
        patch.object(settings, "ELASTICSEARCH_URL", "http://localhost:9200"),
        patch.object(settings, "ES_RETRIEVAL_ENABLED", True),
    ):
        engine = VisualEngine(
            encoder=mock_encoder,
            qdrant_index=mock_qdrant,
            es_index=mock_es,
        )

        query = SearchInput(retrieval_query="test query")
        candidates = await engine.search(query, top_k=1)

        assert len(candidates) == 1
        cand = candidates[0]
        assert cand.video_id == "L01_V001"
        assert cand.frame_id == 100
        assert cand.source == SearchEngineType.VISUAL
        assert cand.keyframe_id == "L01_V001_100"

        # Verify cross-DB _mget enriched nested objects
        assert isinstance(cand.metadata["caption"], dict)
        assert (
            cand.metadata["caption"]["caption"]
            == "Cảnh thành phố ven sông với logo HTV9"
        )
        assert cand.metadata["caption"]["scene"] == ["thành phố ven sông"]

        assert isinstance(cand.metadata["object"], dict)
        assert cand.metadata["object"]["objects_list"] == ["car", "people"]

        assert isinstance(cand.metadata["ocr"], dict)
        assert cand.metadata["ocr"]["ocr_concat"] == "06:30:11"
