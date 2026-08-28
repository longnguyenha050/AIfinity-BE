from app.core.exceptions import AICBaseException
from app.domain.enums import QueryState


class InvalidStateTransitionError(AICBaseException):
    pass


VALID_TRANSITIONS: dict[QueryState, list[QueryState]] = {
    QueryState.CREATED: [QueryState.QUERY_PARSED, QueryState.SEARCHING, QueryState.FAILED],
    QueryState.QUERY_PARSED: [
        QueryState.PENDING_QUERY_REVIEW,  # Mode review
        QueryState.QUERY_APPROVED,  # Mode auto
        QueryState.FAILED,
    ],
    QueryState.PENDING_QUERY_REVIEW: [
        QueryState.PENDING_QUERY_REVIEW,
        QueryState.QUERY_APPROVED,
        QueryState.FAILED,
    ],
    QueryState.QUERY_APPROVED: [
        QueryState.SEARCHING,
        QueryState.ENHANCED,
        QueryState.FAILED,
    ],
    QueryState.ENHANCED: [
        QueryState.PENDING_ENHANCEMENT_REVIEW,  # Mode review
        QueryState.SEARCHING,  # Mode auto
        QueryState.FAILED,
    ],
    QueryState.PENDING_ENHANCEMENT_REVIEW: [
        QueryState.PENDING_ENHANCEMENT_REVIEW,
        QueryState.SEARCHING,
        QueryState.FAILED,
    ],
    QueryState.SEARCHING: [
        QueryState.SEARCHING,
        QueryState.FUSING,
        QueryState.COMPLETED,
        QueryState.COMPLETED_WITH_ERRORS,
        QueryState.FAILED,
    ],
    QueryState.FUSING: [
        QueryState.RERANKING,
        QueryState.COMPLETED,
        QueryState.COMPLETED_WITH_ERRORS,
        QueryState.FAILED,
    ],
    QueryState.RERANKING: [
        QueryState.ANSWERING,
        QueryState.COMPLETED,
        QueryState.COMPLETED_WITH_ERRORS,
        QueryState.FAILED,
    ],
    QueryState.ANSWERING: [
        QueryState.COMPLETED,
        QueryState.COMPLETED_WITH_ERRORS,
        QueryState.FAILED,
    ],
    QueryState.COMPLETED: [],
    QueryState.COMPLETED_WITH_ERRORS: [],
    QueryState.FAILED: [],
}


class QueryStateMachine:
    @staticmethod
    def validate_transition(
        current_state: QueryState, target_state: QueryState
    ) -> None:
        if current_state == target_state and current_state in (
            QueryState.PENDING_QUERY_REVIEW,
            QueryState.PENDING_ENHANCEMENT_REVIEW,
            QueryState.SEARCHING,
        ):
            return

        allowed = VALID_TRANSITIONS.get(current_state, [])
        if target_state not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition query state from {current_state} to {target_state}. Allowed: {allowed}"
            )
