from fastapi import APIRouter, Depends, status

from app.api.dependencies import (
    get_enhancement_service,
    get_query_repository,
    get_query_understanding_service,
)
from app.domain.enums import QueryState
from app.domain.query import QueryRequest
from app.enhancement.service import EnhancementService
from app.query_understanding.service import QueryUnderstandingService
from app.state.repository import QueryStateRepository
from app.workflow.router import WorkflowResult, WorkflowRouter

router = APIRouter()
workflow_router = WorkflowRouter()


@router.post("/search", status_code=status.HTTP_200_OK)
async def search_endpoint(
    req: QueryRequest,
    repo: QueryStateRepository = Depends(get_query_repository),
    parser: QueryUnderstandingService = Depends(get_query_understanding_service),
    enhancer: EnhancementService = Depends(get_enhancement_service),
) -> WorkflowResult:
    """End-to-end search endpoint for AIC 2026 executing Query Understanding -> Enhancement -> Workflow Router -> Result."""
    # 1. Create query state
    record = await repo.create_query(raw_query=req.query, mode=req.mode)

    # 2. Parse Query
    parsed = await parser.parse_query(req.query)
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

    # 3. Enhance Query
    enhanced = await enhancer.enhance_query(parsed)
    record = await repo.update_state(
        query_id=record.query_id,
        target_state=QueryState.ENHANCED,
        expected_version=record.version,
        enhanced_query=enhanced,
    )

    record = await repo.update_state(
        query_id=record.query_id,
        target_state=QueryState.SEARCHING,
        expected_version=record.version,
    )

    # 4. Execute Task Workflow Router (KIS, QA, or TRAKE)
    result = await workflow_router.execute_workflow(parsed, enhanced)

    # 5. Complete state record
    await repo.update_state(
        query_id=record.query_id,
        target_state=QueryState.COMPLETED,
        expected_version=record.version,
    )

    return result
