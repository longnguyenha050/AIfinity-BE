from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import (
    get_query_repository,
    get_query_understanding_service,
    get_workflow_router,
)
from app.core.logging import logger
from app.domain.enums import QueryState, TaskType
from app.domain.query import QueryRequest
from app.query_understanding.service import QueryUnderstandingService
from app.state.repository import QueryStateRepository
from app.telemetry.trace import terminal_query_state
from app.workflow.router import WorkflowResult, WorkflowRouter

router = APIRouter()


@router.post("/search", status_code=status.HTTP_200_OK)
async def search_endpoint(
    req: QueryRequest,
    repo: QueryStateRepository = Depends(get_query_repository),
    parser: QueryUnderstandingService = Depends(get_query_understanding_service),
    workflow_router: WorkflowRouter = Depends(get_workflow_router),
) -> WorkflowResult:
    """Legacy one-shot search endpoint: Query Understanding -> retrieval workflow."""
    # 1. Create query state
    retrieval_top_k, fusion_top_k, rerank_top_k, qa_top_k = req.get_effective_top_ks()
    engine_top_ks = req.get_engine_top_ks()
    record = await repo.create_query(
        raw_query=req.query,
        language=req.language,
        mode=req.mode,
        task_type=req.task_type,
        rerank_mode=req.rerank_mode,
        retrieval_top_k=retrieval_top_k,
        visual_top_k=engine_top_ks["visual"],
        caption_top_k=engine_top_ks["caption"],
        ocr_top_k=engine_top_ks["ocr"],
        object_top_k=engine_top_ks["object"],
        fusion_top_k=fusion_top_k,
        rerank_top_k=rerank_top_k,
        vlm_rerank_top_k=req.vlm_rerank_top_k,
        qa_top_k=qa_top_k,
    )

    try:
        task_type_override = (
            None
            if req.task_type in (None, "auto")
            else (
                TaskType(req.task_type)
                if isinstance(req.task_type, str)
                else req.task_type
            )
        )

        # 2. Parse Query
        parsed = await parser.parse_query(
            req.query, language=req.language, task_type_override=task_type_override
        )
        record = await repo.update_state(
            query_id=record.query_id,
            target_state=QueryState.QUERY_PARSED,
            expected_version=record.version,
            parsed_query=parsed,
        )

        record = await repo.update_state(
            query_id=record.query_id,
            target_state=QueryState.QUERY_APPROVED,
            expected_version=record.version,
        )

        record = await repo.update_state(
            query_id=record.query_id,
            target_state=QueryState.SEARCHING,
            expected_version=record.version,
        )

        # 4. Execute Task Workflow Router (KIS, QA, or TRAKE) with effective top-k parameters
        async def persist_workflow_stage(stage: str) -> None:
            nonlocal record
            record = await repo.update_state(
                query_id=record.query_id,
                target_state=QueryState(stage),
                expected_version=record.version,
                action_note=f"workflow_{stage.lower()}",
            )

        result = await workflow_router.execute_workflow(
            parsed,
            retrieval_top_k=retrieval_top_k,
            fusion_top_k=fusion_top_k,
            rerank_top_k=rerank_top_k,
            qa_top_k=qa_top_k,
            rerank_mode=req.rerank_mode,
            vlm_rerank_top_k=req.vlm_rerank_top_k,
            engine_top_ks=engine_top_ks,
            on_stage=persist_workflow_stage,
        )
        engine_traces = (
            [t.model_dump() for t in workflow_router.last_trace.engine_traces]
            if workflow_router.last_trace
            else []
        )

        # 5. Complete state record with engine telemetry
        result.query_id = record.query_id
        from app.telemetry.token_usage import compute_token_usage_summary
        result.token_usage = compute_token_usage_summary(
            parsed_query=parsed,
            engine_traces=engine_traces,
        )

        await repo.update_state(
            query_id=record.query_id,
            target_state=terminal_query_state(engine_traces),
            expected_version=record.version,
            engine_traces=engine_traces,
            workflow_result=result,
        )
        return result

    except Exception as e:
        logger.error(f"Search pipeline failed for query '{record.query_id}': {e}")
        try:
            await repo.update_state(
                query_id=record.query_id,
                target_state=QueryState.FAILED,
                expected_version=record.version,
                action_note=f"search_failed: {e}",
            )
        except Exception as update_err:  # noqa: BLE001 - best-effort state cleanup
            logger.error(
                f"Failed to transition query '{record.query_id}' to FAILED: {update_err}"
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Search pipeline execution error: {e}",
        ) from e
