from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.api.dependencies import (
    get_query_repository,
    get_query_understanding_service,
    get_workflow_router,
)
from app.core.config import settings
from app.core.constants import (
    DEFAULT_TOP_K_FUSION,
    DEFAULT_TOP_K_RERANK,
    DEFAULT_TOP_K_RETRIEVAL,
)
from app.core.logging import logger
from app.domain.enums import QueryState, TaskType
from app.domain.query import ParsedQuery, QueryRequest
from app.query_understanding.service import QueryUnderstandingService
from app.retrieval.plan_descriptor import build_retrieval_plan_descriptor
from app.state.machine import InvalidStateTransitionError
from app.state.repository import (
    ConcurrencyError,
    QueryNotFoundError,
    QueryStateRepository,
)
from app.telemetry.trace import terminal_query_state
from app.workflow.router import WorkflowResult, WorkflowRouter

router = APIRouter()


def _trace_parsed_query(parsed_query: ParsedQuery | None) -> ParsedQuery | None:
    """Backfill the model label for traces created before telemetry stored it."""
    if (
        parsed_query is not None
        and parsed_query.understanding_source == "llm"
        and not parsed_query.understanding_model
    ):
        return parsed_query.model_copy(
            update={"understanding_model": f"azure_foundry:{settings.AZURE_FOUNDRY_DEPLOYMENT}"}
        )
    return parsed_query


def _with_plan_descriptor(record):
    if record.parsed_query is None or record.retrieval_plan_descriptor is not None:
        return record
    return record.model_copy(
        update={
            "retrieval_plan_descriptor": build_retrieval_plan_descriptor(
                record.parsed_query
            )
        }
    )


class ApproveQueryRequest(BaseModel):
    version: int


class RerunQueryRequest(BaseModel):
    """A user-edited plan to execute as a new, auditable query run."""

    parsed_query: ParsedQuery


def _task_override(task_type: TaskType | str | None) -> TaskType | None:
    return None if task_type in (None, "auto") else TaskType(task_type)


@router.get("/queries/history")
async def list_query_history_endpoint(
    limit: int = 50, repo: QueryStateRepository = Depends(get_query_repository)
):
    return [_with_plan_descriptor(record) for record in await repo.list_history(limit=limit)]


@router.post("/queries", status_code=status.HTTP_201_CREATED)
async def create_query_endpoint(
    req: QueryRequest, repo: QueryStateRepository = Depends(get_query_repository)
):
    """Create the trace immediately; QU is intentionally a separate, observable step."""
    retrieval_top_k, fusion_top_k, rerank_top_k, qa_top_k = req.get_effective_top_ks()
    engine_top_ks = req.get_engine_top_ks()
    return await repo.create_query(
        raw_query=req.query,
        language=req.language,
        mode=req.mode,
        task_type=_task_override(req.task_type),
        rerank_mode=req.rerank_mode,
        retrieval_top_k=retrieval_top_k,
        fusion_top_k=fusion_top_k,
        rerank_top_k=rerank_top_k,
        vlm_rerank_top_k=req.vlm_rerank_top_k,
        qa_top_k=qa_top_k,
        visual_top_k=engine_top_ks["visual"],
        caption_top_k=engine_top_ks["caption"],
        ocr_top_k=engine_top_ks["ocr"],
        object_top_k=engine_top_ks["object"],
    )


@router.post("/queries/{query_id}/understand")
async def understand_query_endpoint(
    query_id: str,
    repo: QueryStateRepository = Depends(get_query_repository),
    parser: QueryUnderstandingService = Depends(get_query_understanding_service),
):
    """Run Query Understanding after a trace exists, so the frontend can show it running."""
    record = await repo.get_query(query_id)
    if record.state != QueryState.CREATED:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot understand query in state '{record.state}'.",
        )
    try:
        started_at = time.perf_counter()
        parsed = await parser.parse_query(
            record.raw_query,
            language=record.language,
            task_type_override=_task_override(record.task_type),
        )
        latency_ms = (time.perf_counter() - started_at) * 1000
        record = await repo.update_state(
            query_id,
            QueryState.QUERY_PARSED,
            record.version,
            action_note="query_parsed",
            parsed_query=parsed,
            retrieval_plan_descriptor=build_retrieval_plan_descriptor(parsed),
            query_understanding_latency_ms=latency_ms,
        )
        next_state = (
            QueryState.PENDING_QUERY_REVIEW
            if record.mode == "review"
            else QueryState.QUERY_APPROVED
        )
        record = await repo.update_state(
            query_id,
            next_state,
            record.version,
            action_note="pending_query_review"
            if next_state == QueryState.PENDING_QUERY_REVIEW
            else "auto_approved",
        )
        if next_state == QueryState.QUERY_APPROVED:
            record = await repo.update_state(
                query_id,
                QueryState.SEARCHING,
                record.version,
                action_note="ready_for_search",
            )
        return record
    except Exception as exc:
        logger.error("Query understanding failed for %s: %s", query_id, exc)
        try:
            await repo.update_state(
                query_id,
                QueryState.FAILED,
                record.version,
                action_note=f"understanding_failed: {exc}",
            )
        except Exception as state_exc:  # noqa: BLE001 - preserve the original API error
            logger.warning(
                "Failed to persist query-understanding failure: %s", state_exc
            )
        raise HTTPException(
            status_code=500, detail=f"Query understanding error: {exc}"
        ) from exc


@router.get("/queries/{query_id}")
async def get_query_endpoint(
    query_id: str, repo: QueryStateRepository = Depends(get_query_repository)
):
    try:
        return _with_plan_descriptor(await repo.get_query(query_id))
    except QueryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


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
            "language": record.language,
            "task_type": record.task_type,
            "parsed_query": _trace_parsed_query(record.parsed_query),
            "retrieval_plan_descriptor": (
                record.retrieval_plan_descriptor
                or (
                    build_retrieval_plan_descriptor(record.parsed_query)
                    if record.parsed_query
                    else None
                )
            ),
            "created_at": record.created_at,
            "query_understanding_latency_ms": record.query_understanding_latency_ms,
            "search_started_at": record.search_started_at,
            "search_completed_at": record.search_completed_at,
            "search_duration_ms": record.search_duration_ms,
            "visual_top_k": record.visual_top_k,
            "caption_top_k": record.caption_top_k,
            "ocr_top_k": record.ocr_top_k,
            "object_top_k": record.object_top_k,
            "engine_traces": record.engine_traces,
            "token_usage": record.token_usage,
            "audit_log": record.audit_log,
            "version": record.version,
        }
    except QueryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/queries/{query_id}/result", response_model=WorkflowResult)
async def get_query_result_endpoint(
    query_id: str, repo: QueryStateRepository = Depends(get_query_repository)
) -> WorkflowResult:
    """Return the persisted workflow output for refresh/history recovery."""
    try:
        record = await repo.get_query(query_id)
    except QueryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if record.workflow_result is None:
        raise HTTPException(
            status_code=404, detail="Workflow result is not available yet."
        )
    return record.workflow_result


@router.patch("/queries/{query_id}/parsed-query")
async def patch_parsed_query_endpoint(
    query_id: str,
    parsed_query: ParsedQuery,
    expected_version: int,
    repo: QueryStateRepository = Depends(get_query_repository),
):
    record = await repo.get_query(query_id)
    if record.state != QueryState.PENDING_QUERY_REVIEW:
        raise HTTPException(
            status_code=400,
            detail="Parsed query can only be edited while PENDING_QUERY_REVIEW.",
        )
    try:
        parsed_query.language = record.language
        return await repo.update_state(
            query_id,
            record.state,
            expected_version,
            action_note="modified_parsed_query",
            parsed_query=parsed_query,
            retrieval_plan_descriptor=build_retrieval_plan_descriptor(parsed_query),
            task_type=parsed_query.task_type,
        )
    except (ConcurrencyError, InvalidStateTransitionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/queries/{query_id}/approve-query")
async def approve_query_endpoint(
    query_id: str,
    req: ApproveQueryRequest,
    repo: QueryStateRepository = Depends(get_query_repository),
):
    try:
        record = await repo.update_state(
            query_id,
            QueryState.QUERY_APPROVED,
            req.version,
            action_note="manually_approved",
        )
        return await repo.update_state(
            query_id,
            QueryState.SEARCHING,
            record.version,
            action_note="ready_for_search",
        )
    except (QueryNotFoundError, ConcurrencyError, InvalidStateTransitionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/queries/{query_id}/rerun")
async def rerun_query_endpoint(
    query_id: str,
    req: RerunQueryRequest,
    repo: QueryStateRepository = Depends(get_query_repository),
):
    """Start a new execution from an edited plan without changing its source run."""
    try:
        source = await repo.get_query(query_id)
    except QueryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    parsed = req.parsed_query
    parsed.language = source.language
    record = await repo.create_query(
        raw_query=parsed.raw_query or source.raw_query,
        language=source.language,
        mode="auto",
        task_type=parsed.task_type,
        rerank_mode=source.rerank_mode,
        retrieval_top_k=source.retrieval_top_k,
        fusion_top_k=source.fusion_top_k,
        rerank_top_k=source.rerank_top_k,
        vlm_rerank_top_k=source.vlm_rerank_top_k,
        qa_top_k=source.qa_top_k,
        visual_top_k=source.visual_top_k,
        caption_top_k=source.caption_top_k,
        ocr_top_k=source.ocr_top_k,
        object_top_k=source.object_top_k,
    )
    record = await repo.update_state(
        record.query_id,
        QueryState.QUERY_PARSED,
        record.version,
        action_note=f"rerun_plan_from:{source.query_id}",
        parsed_query=parsed,
        retrieval_plan_descriptor=build_retrieval_plan_descriptor(parsed),
        task_type=parsed.task_type,
    )
    record = await repo.update_state(
        record.query_id,
        QueryState.QUERY_APPROVED,
        record.version,
        action_note="rerun_plan_approved",
    )
    return await repo.update_state(
        record.query_id,
        QueryState.SEARCHING,
        record.version,
        action_note="ready_for_search",
    )


@router.post("/queries/{query_id}/execute")
async def execute_approved_query_endpoint(
    query_id: str,
    repo: QueryStateRepository = Depends(get_query_repository),
    workflow_router: WorkflowRouter = Depends(get_workflow_router),
) -> WorkflowResult:
    record = await repo.get_query(query_id)
    if (
        record.state
        in (
            QueryState.COMPLETED,
            QueryState.COMPLETED_WITH_ERRORS,
        )
        and record.workflow_result is not None
    ):
        return record.workflow_result
    if not record.parsed_query or record.state != QueryState.SEARCHING:
        raise HTTPException(
            status_code=400,
            detail="Query must be understood and ready for search before execution.",
        )
    parsed_query = record.parsed_query
    if record.execution_claimed:
        raise HTTPException(
            status_code=409, detail="Query execution is already running."
        )
    try:
        record = await repo.update_state(
            query_id,
            QueryState.SEARCHING,
            record.version,
            action_note="execution_claimed",
            execution_claimed=True,
        )
    except ConcurrencyError as exc:
        raise HTTPException(
            status_code=409, detail="Query execution was claimed concurrently."
        ) from exc
    try:

        async def persist_workflow_stage(stage: str) -> None:
            nonlocal record
            record = await repo.update_state(
                query_id,
                QueryState(stage),
                record.version,
                action_note=f"workflow_{stage.lower()}",
            )

        result = await workflow_router.execute_workflow(
            parsed_query,
            retrieval_top_k=record.retrieval_top_k or DEFAULT_TOP_K_RETRIEVAL,
            fusion_top_k=record.fusion_top_k or DEFAULT_TOP_K_FUSION,
            rerank_top_k=record.rerank_top_k or DEFAULT_TOP_K_RERANK,
            qa_top_k=record.qa_top_k or 3,
            rerank_mode=record.rerank_mode,
            vlm_rerank_top_k=record.vlm_rerank_top_k,
            engine_top_ks={
                "visual": record.visual_top_k or record.retrieval_top_k or DEFAULT_TOP_K_RETRIEVAL,
                "caption": record.caption_top_k or record.retrieval_top_k or DEFAULT_TOP_K_RETRIEVAL,
                "ocr": record.ocr_top_k or record.retrieval_top_k or DEFAULT_TOP_K_RETRIEVAL,
                "object": record.object_top_k or record.retrieval_top_k or DEFAULT_TOP_K_RETRIEVAL,
            },
            on_stage=persist_workflow_stage,
        )
        traces = (
            [trace.model_dump() for trace in workflow_router.last_trace.engine_traces]
            if workflow_router.last_trace
            else []
        )
        terminal_state = terminal_query_state(traces)
        result.query_id = query_id
        from app.telemetry.token_usage import compute_token_usage_summary
        result.token_usage = compute_token_usage_summary(
            parsed_query=parsed_query,
            engine_traces=traces,
        )
        await repo.update_state(
            query_id,
            terminal_state,
            record.version,
            action_note=(
                "workflow_completed_with_errors"
                if terminal_state == QueryState.COMPLETED_WITH_ERRORS
                else "workflow_completed"
            ),
            engine_traces=traces,
            workflow_result=result,
        )
        return result
    except Exception as exc:
        logger.error("Execution failed for %s: %s", query_id, exc)
        try:
            await repo.update_state(
                query_id,
                QueryState.FAILED,
                record.version,
                action_note=f"execution_failed: {exc}",
            )
        except Exception as state_exc:  # noqa: BLE001 - preserve the original API error
            logger.warning("Failed to persist query-execution failure: %s", state_exc)
        raise HTTPException(
            status_code=500, detail=f"Query execution error: {exc}"
        ) from exc
