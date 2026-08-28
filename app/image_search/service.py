from __future__ import annotations

import time
import uuid
from typing import Any
from urllib.parse import quote

import httpx

from app.core.config import settings
from app.core.exceptions import RetrievalError
from app.core.logging import logger
from app.domain.enums import SearchEngineType
from app.domain.result import KISCandidate
from app.image_search.input_image import NormalizedInputImage
from app.image_search.schemas import (
    ImageSearchOptions,
    ImageSearchResult,
    InputImageMetadata,
)
from app.retrieval.dataset_registry import DatasetRegistry
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.visual.encoder import (
    FakeSiglipEncoder,
    RemoteSiglipEncoder,
    VisionTextEncoder,
)
from app.retrieval.visual.qdrant_index import QdrantIndex


def _make_thumbnail_url(video_id: str, frame_id: int, keyframe_index: Any = None) -> str:
    escaped_video_id = quote(str(video_id), safe="")
    if keyframe_index is not None and str(keyframe_index).strip() != "":
        return f"/api/v1/keyframes/{escaped_video_id}/{frame_id}/image?keyframe_index={quote(str(keyframe_index), safe='')}"
    return f"/api/v1/keyframes/{escaped_video_id}/{frame_id}/image"


class ImageSearchService:
    """Orchestrates image-only video retrieval against Qdrant SigLIP2 index."""

    def __init__(
        self,
        dataset_registry: DatasetRegistry | None = None,
        encoder: VisionTextEncoder | None = None,
        qdrant_index: QdrantIndex | None = None,
        es_index: ElasticsearchIndex | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.dataset_registry = dataset_registry
        self.http_client = http_client
        self.encoder = encoder or (
            FakeSiglipEncoder(dim=settings.SIGLIP_VECTOR_SIZE)
            if settings.SIGLIP_FAKE_ENABLED
            else RemoteSiglipEncoder(http_client=http_client)
        )
        self.qdrant_index = qdrant_index
        self.es_index = es_index

    def _get_qdrant_index(self, language: str) -> QdrantIndex:
        if self.dataset_registry is not None:
            return self.dataset_registry.get_qdrant(language)  # type: ignore[arg-type]
        if self.qdrant_index is not None:
            return self.qdrant_index
        return QdrantIndex(
            collection_name=settings.qdrant_collection_for(language),  # type: ignore[arg-type]
            http_client=self.http_client,
        )

    def _get_es_index(self, language: str) -> ElasticsearchIndex:
        if self.dataset_registry is not None:
            return self.dataset_registry.get_es(language)  # type: ignore[arg-type]
        if self.es_index is not None:
            return self.es_index
        return ElasticsearchIndex(
            index_name=settings.es_index_for(language),  # type: ignore[arg-type]
        )

    async def search(
        self,
        input_image: NormalizedInputImage,
        options: ImageSearchOptions,
        query_id: str | None = None,
    ) -> ImageSearchResult:
        started_at = time.perf_counter()
        active_query_id = query_id or str(uuid.uuid4())
        lang = options.language

        # 1. Encode image to normalized SigLIP2 vector
        try:
            vector = await self.encoder.encode_image(input_image)
        except Exception as exc:
            logger.error("Image embedding failed for query_id={}: {}", active_query_id, exc)
            raise RetrievalError(f"Failed to compute image embedding: {exc}") from exc

        # 2. Query Qdrant with siglip2 named vector
        qdrant = self._get_qdrant_index(lang)
        collection = getattr(qdrant, "collection_name", "embeddings")
        db_name = f"qdrant:{collection}[siglip2]"

        try:
            matches = await qdrant.search(
                query_vector=vector,
                top_k=options.visual_top_k,
                using_vector="siglip2",
            )
        except Exception as exc:
            logger.error("Qdrant visual search failed for query_id={}: {}", active_query_id, exc)
            raise RetrievalError(f"Qdrant visual search failed: {exc}") from exc

        # 3. Deduplicate matches while preserving order
        seen_keys: set[str] = set()
        deduped_matches: list[dict[str, Any]] = []
        for m in matches:
            vid = str(m.get("video_id", ""))
            fid = int(m.get("frame_id", 0))
            kfid = str(m.get("full_keyframe_id") or f"{vid}_{fid}")
            if kfid in seen_keys:
                continue
            seen_keys.add(kfid)
            deduped_matches.append(m)

        # 4. Cross-DB mget from Elasticsearch for metadata enrichment (optional)
        if settings.IMAGE_SEARCH_ENRICH_FROM_ES:
            es = self._get_es_index(lang)
            doc_ids = [m["point_id"] for m in deduped_matches if m.get("point_id")]
            if doc_ids:
                try:
                    extracted_map = await es.mget_extracts(doc_ids)
                    for m in deduped_matches:
                        pid = m.get("point_id")
                        if pid and pid in extracted_map:
                            ext = extracted_map[pid]
                            if ext.get("caption"):
                                m["caption"] = ext["caption"]
                            if ext.get("object"):
                                m["object"] = ext["object"]
                            if ext.get("ocr"):
                                m["ocr"] = ext["ocr"]
                except Exception as me:  # noqa: BLE001 - optional cross-DB enrichment
                    logger.warning("Elasticsearch enrichment failed (falling back to raw Qdrant matches): {}", me)
        # 5. Build KISCandidate models
        candidates: list[KISCandidate] = []
        emb_mode = getattr(self.encoder, "embedding_mode", "remote")
        for m in deduped_matches:
            raw_score = float(m.get("score", 0.0))
            vid = str(m.get("video_id", ""))
            fid = int(m.get("frame_id", 0))
            kidx = m.get("keyframe_index")
            pts = m.get("pts_time") or m.get("timestamp")
            m["embedding_mode"] = emb_mode

            cand = KISCandidate(
                video_id=vid,
                frame_id=fid,
                score=raw_score,
                fused_score=raw_score,
                evidence=[],
                timestamp=float(pts) if pts is not None else None,
                watch_url=m.get("watch_url"),
                keyframe_index=int(kidx) if isinstance(kidx, (int, str)) and str(kidx).isdigit() else None,
                image_path=m.get("relative_keyframe_path") or m.get("image_path"),
                thumbnail_url=_make_thumbnail_url(vid, fid, kidx),
                source=SearchEngineType.VISUAL.value,
                metadata=m,
            )
            candidates.append(cand)

        # 6. Slice to result_top_k
        final_results = candidates[: options.result_top_k]

        duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
        top_score = final_results[0].score if final_results else 0.0

        trace_info = {
            "engine": "visual",
            "retrieval_mode": "live",
            "database": db_name,
            "candidates_count": len(candidates),
            "top_score": top_score,
            "embedding_mode": emb_mode,
            "duration_ms": duration_ms,
        }

        input_meta = InputImageMetadata(
            sha256=input_image.sha256,
            mime_type=input_image.mime_type,
            width=input_image.width,
            height=input_image.height,
            byte_size=len(input_image.bytes),
        )

        return ImageSearchResult(
            query_id=active_query_id,
            search_type="image",
            results=final_results,
            engine_traces=[trace_info],
            input_image=input_meta,
            duration_ms=duration_ms,
        )
