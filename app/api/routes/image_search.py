from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.dependencies import get_image_search_service, get_query_repository
from app.core.config import settings
from app.core.exceptions import (
    CorruptedImageError,
    ImageTooLargeError,
    ImageValidationError,
    UnsupportedImageFormatError,
)
from app.domain.enums import QueryState, TaskType
from app.domain.query import Language
from app.domain.result import KISResult
from app.image_search.input_image import validate_and_normalize_image
from app.image_search.schemas import (
    ImageSearchOptions,
    ImageSearchResult,
    InputImageMetadata,
)
from app.image_search.service import ImageSearchService
from app.state.repository import QueryStateRepository

router = APIRouter(tags=["Image Search"])


@router.post(
    "/search/image",
    response_model=ImageSearchResult,
    status_code=status.HTTP_200_OK,
)
async def search_image_endpoint(
    image: UploadFile = File(..., description="Query image file (JPEG, PNG, or WebP)"),
    language: Language = Form(default="vi"),
    visual_top_k: int = Form(default=settings.IMAGE_SEARCH_DEFAULT_VISUAL_TOP_K, ge=1, le=500),
    result_top_k: int = Form(default=settings.IMAGE_SEARCH_DEFAULT_RESULT_TOP_K, ge=1, le=100),
    service: ImageSearchService = Depends(get_image_search_service),
    repo: QueryStateRepository = Depends(get_query_repository),
) -> ImageSearchResult:
    """Execute image-only visual retrieval against indexed SigLIP2 video keyframes."""
    # 1. Read raw bytes with size guarding
    max_bytes = settings.IMAGE_SEARCH_MAX_UPLOAD_BYTES
    chunk_size = 64 * 1024
    raw_chunks: list[bytes] = []
    total_read = 0

    while True:
        chunk = await image.read(chunk_size)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Image upload exceeds maximum allowed size ({max_bytes} bytes)",
            )
        raw_chunks.append(chunk)

    raw_bytes = b"".join(raw_chunks)
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded image is empty",
        )

    # 2. Validate and normalize image
    try:
        normalized = validate_and_normalize_image(
            raw_bytes=raw_bytes,
            declared_content_type=image.content_type,
        )
    except ImageTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except (UnsupportedImageFormatError, ImageValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except CorruptedImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    options = ImageSearchOptions(
        language=language,
        visual_top_k=visual_top_k,
        result_top_k=result_top_k,
    )

    input_meta = InputImageMetadata(
        sha256=normalized.sha256,
        mime_type=normalized.mime_type,
        width=normalized.width,
        height=normalized.height,
        byte_size=len(normalized.bytes),
    )

    # 3. Create persistent query record
    record = await repo.create_query(
        raw_query="[Image search]",
        language=language,
        mode="auto",
        task_type=TaskType.KIS,
        rerank_mode="off",
        visual_top_k=visual_top_k,
        retrieval_top_k=result_top_k,
        input_type="image",
        input_image=input_meta,
    )

    # 4. Transition to SEARCHING
    now = datetime.now(timezone.utc)
    record = await repo.update_state(
        query_id=record.query_id,
        target_state=QueryState.SEARCHING,
        expected_version=record.version,
        search_started_at=now,
        audit_action="image_search_started",
    )

    # 5. Execute search
    try:
        search_result = await service.search(
            input_image=normalized,
            options=options,
            query_id=record.query_id,
        )
    except Exception as exc:
        await repo.update_state(
            query_id=record.query_id,
            target_state=QueryState.FAILED,
            expected_version=record.version,
            audit_action="image_search_failed",
            audit_details={"error": str(exc)},
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Image search retrieval failed: {exc}",
        ) from exc

    # 6. Finalize query state to COMPLETED
    completed_at = datetime.now(timezone.utc)
    await repo.update_state(
        query_id=record.query_id,
        target_state=QueryState.COMPLETED,
        expected_version=record.version,
        workflow_result=KISResult(results=search_result.results),
        has_workflow_result=True,
        engine_traces=search_result.engine_traces,
        search_completed_at=completed_at,
        search_duration_ms=search_result.duration_ms,
        audit_action="image_search_completed",
        audit_details={"results_count": len(search_result.results)},
    )

    return search_result
