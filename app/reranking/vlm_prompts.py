from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from app.core.config import settings
from app.domain.query import ParsedQuery
from app.fusion.rrf import FusedCandidate

VLM_RERANK_SYSTEM_PROMPT = """You are an expert Visual-Language Reranker for video retrieval (AIC 2026).
You will receive:
1. Q: The original query text.
2. R: Structured requirements (actions, objects, attributes, unique visual clues, requested text).
3. A sequence of candidate keyframe images, each preceded by its candidate index (i) and short metadata.

Task:
Evaluate each candidate keyframe image strictly against all requirements in Q and R.
- Score 1.00: The keyframe clearly and unambiguously verifies ALL critical visual requirements (subject, primary action, distinctive attributes, color, visible objects/text).
- Score 0.70: Major subject and action match, with only one minor, non-critical detail missing or uncertain.
- Score 0.40: Broad generic scene match, but missing core subject/action or conflicting on distinctive attributes (e.g. wrong shirt color, different vehicle).
- Score 0.00: Contradicts visual requirements (e.g. shirtless instead of red shirt, walking instead of cycling) or completely irrelevant scene.

CRITICAL RULES:
1. Prioritize visual evidence from the attached image over textual metadata.
2. Do not hallucinate. If a detail cannot be seen in the image, do not assume it exists.
3. Output MUST be valid JSON only matching the schema: {"e":[{"i":0,"s":0.95},{"i":1,"s":0.0}]}
4. Output every candidate index exactly once. Do not include candidate IDs, markdown formatting, or explanation text.
"""


def build_vlm_content_blocks(
    raw_query: str,
    parsed_query: ParsedQuery | None,
    image_candidates: Sequence[tuple[int, FusedCandidate, str]],
) -> list[dict[str, Any]]:
    """Build multi-modal OpenAI user content blocks exclusively for candidates with valid images."""
    requirements: dict[str, list[str]] = {}
    if parsed_query is not None:
        requirements = {
            "a": [
                *parsed_query.caption_caption_queries,
                *parsed_query.caption_scene_queries,
                *parsed_query.caption_actions,
                *parsed_query.caption_relations,
                *parsed_query.caption_unique_clues,
            ],
            "o": parsed_query.ocr_queries,
            "b": parsed_query.object_queries,
        }

    header_text = (
        f"Q: {raw_query}\n"
        f"R: {json.dumps(requirements, ensure_ascii=False, separators=(',', ':'))}\n"
        f"Evaluate the following {len(image_candidates)} candidate keyframes visually:"
    )

    blocks: list[dict[str, Any]] = [{"type": "text", "text": header_text}]
    detail_mode = settings.VLM_RERANK_IMAGE_DETAIL or "low"

    for vlm_idx, fused, data_url in image_candidates:
        cand = fused.candidate
        meta = cand.metadata or {}
        caption = meta.get("caption") or {}
        caption_text = (
            caption.get("caption")
            if isinstance(caption, dict)
            else str(caption)
            if caption
            else ""
        )
        ocr_text = (
            meta.get("ocr", {}).get("ocr_concat")
            if isinstance(meta.get("ocr"), dict)
            else ""
        )

        desc_parts = [
            f"Candidate i={vlm_idx}",
            f"Video: {cand.video_id}",
            f"Frame: {cand.frame_id}",
        ]
        if caption_text:
            desc_parts.append(f"Caption: {caption_text[:120]}")
        if ocr_text:
            desc_parts.append(f"OCR: {ocr_text[:60]}")

        blocks.append(
            {
                "type": "text",
                "text": " | ".join(desc_parts),
            }
        )

        blocks.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": data_url,
                    "detail": detail_mode,
                },
            }
        )

    return blocks
