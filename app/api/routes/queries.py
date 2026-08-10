from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.api.dependencies import (
    get_enhancement_service,
    get_query_repository,
    get_query_understanding_service,
)
from app.domain.enums import QueryState
from app.domain.query import EnhancedQuery, ParsedQuery, QueryRequest
from app.enhancement.service import EnhancementService
from app.query_understanding.service import QueryUnderstandingService
from app.state.machine import InvalidStateTransitionError
from app.state.repository import (
    ConcurrencyError,
    QueryNotFoundError,
    QueryStateRepository,
)

router = APIRouter()


class ApproveQueryRequest(BaseModel):
    version: int


@router.post("/queries", status_code=status.HTTP_201_CREATED)
async def create_query_endpoint(
    req: QueryRequest,
    repo: QueryStateRepository = Depends(get_query_repository),
    parser: QueryUnderstandingService = Depends(get_query_understanding_service),
    enhancer: EnhancementService = Depends(get_enhancement_service),
):
    record = await repo.create_query(raw_query=req.query, mode=req.mode)

    # Run query understanding
    parsed = await parser.parse_query(req.query)

    # Determine target state based on mode
    target_state = (
        QueryState.QUERY_APPROVED
        if req.mode == "auto"
        else QueryState.PENDING_QUERY_REVIEW
    )

    # Transition CREATED -> QUERY_PARSED -> (PENDING_QUERY_REVIEW | QUERY_APPROVED)
    record = await repo.update_state(
        query_id=record.query_id,
        target_state=QueryState.QUERY_PARSED,
        expected_version=record.version,
        action_note="query_parsed",
        parsed_query=parsed,
    )

    record = await repo.update_state(
        query_id=record.query_id,
        target_state=target_state,
        expected_version=record.version,
        action_note="auto_approved" if req.mode == "auto" else "pending_review",
    )

    # If mode is auto, automatically trigger query enhancement
    if req.mode == "auto":
        enhanced = await enhancer.enhance_query(parsed)
        record = await repo.update_state(
            query_id=record.query_id,
            target_state=QueryState.ENHANCED,
            expected_version=record.version,
            action_note="query_enhanced",
            enhanced_query=enhanced,
        )
        record = await repo.update_state(
            query_id=record.query_id,
            target_state=QueryState.SEARCHING,
            expected_version=record.version,
            action_note="ready_for_search",
        )

    return record


@router.get("/queries/{query_id}")
async def get_query_endpoint(
    query_id: str, repo: QueryStateRepository = Depends(get_query_repository)
):
    try:
        return await repo.get_query(query_id)
    except QueryNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.get("/queries/{query_id}/trace")
async def get_query_trace_endpoint(
    query_id: str, repo: QueryStateRepository = Depends(get_query_repository)
):
    try:
        record = await repo.get_query(query_id)
        return {
            "query_id": record.query_id,
            "state": record.state,
            "mode": record.mode,
            "parsed_query": record.parsed_query,
            "enhanced_query": record.enhanced_query,
            "audit_log": record.audit_log,
            "version": record.version,
        }
    except QueryNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.patch("/queries/{query_id}/parsed-query")
async def patch_parsed_query_endpoint(
    query_id: str,
    parsed_query: ParsedQuery,
    expected_version: int,
    repo: QueryStateRepository = Depends(get_query_repository),
):
    try:
        record = await repo.get_query(query_id)
        if record.state != QueryState.PENDING_QUERY_REVIEW:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Cannot edit parsed query in state '{record.state}'. Must be PENDING_QUERY_REVIEW.",
            )

        updated_record = await repo.update_state(
            query_id=query_id,
            target_state=record.state,
            expected_version=expected_version,
            action_note="modified_parsed_query",
            parsed_query=parsed_query,
        )
        return updated_record
    except (QueryNotFoundError, ConcurrencyError, InvalidStateTransitionError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post("/queries/{query_id}/approve-query")
async def approve_query_endpoint(
    query_id: str,
    req: ApproveQueryRequest,
    repo: QueryStateRepository = Depends(get_query_repository),
    enhancer: EnhancementService = Depends(get_enhancement_service),
):
    try:
        record = await repo.update_state(
            query_id=query_id,
            target_state=QueryState.QUERY_APPROVED,
            expected_version=req.version,
            action_note="manually_approved",
        )

        # Trigger enhancement after approval
        if record.parsed_query:
            enhanced = await enhancer.enhance_query(record.parsed_query)
            record = await repo.update_state(
                query_id=query_id,
                target_state=QueryState.ENHANCED,
                expected_version=record.version,
                action_note="query_enhanced",
                enhanced_query=enhanced,
            )
            target_next = (
                QueryState.PENDING_ENHANCEMENT_REVIEW
                if record.mode == "review"
                else QueryState.SEARCHING
            )
            record = await repo.update_state(
                query_id=query_id,
                target_state=target_next,
                expected_version=record.version,
                action_note="enhancement_review_or_search",
            )

        return record
    except (QueryNotFoundError, ConcurrencyError, InvalidStateTransitionError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.patch("/queries/{query_id}/enhancement")
async def patch_enhancement_endpoint(
    query_id: str,
    enhanced_query: EnhancedQuery,
    expected_version: int,
    repo: QueryStateRepository = Depends(get_query_repository),
):
    try:
        record = await repo.get_query(query_id)
        if record.state != QueryState.PENDING_ENHANCEMENT_REVIEW:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Cannot edit enhancement in state '{record.state}'. Must be PENDING_ENHANCEMENT_REVIEW.",
            )

        updated_record = await repo.update_state(
            query_id=query_id,
            target_state=record.state,
            expected_version=expected_version,
            action_note="modified_enhancement",
            enhanced_query=enhanced_query,
        )
        return updated_record
    except (QueryNotFoundError, ConcurrencyError, InvalidStateTransitionError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post("/queries/{query_id}/approve-enhancement")
async def approve_enhancement_endpoint(
    query_id: str,
    req: ApproveQueryRequest,
    repo: QueryStateRepository = Depends(get_query_repository),
):
    try:
        record = await repo.update_state(
            query_id=query_id,
            target_state=QueryState.SEARCHING,
            expected_version=req.version,
            action_note="enhancement_manually_approved",
        )
        return record
    except (QueryNotFoundError, ConcurrencyError, InvalidStateTransitionError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
