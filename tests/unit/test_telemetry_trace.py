from app.domain.enums import QueryState
from app.telemetry.trace import terminal_query_state


def test_terminal_query_state_reports_partial_failure():
    assert terminal_query_state([{"retrieval_mode": "live"}]) == QueryState.COMPLETED
    assert (
        terminal_query_state([{"retrieval_mode": "live"}, {"retrieval_mode": "error"}])
        == QueryState.COMPLETED_WITH_ERRORS
    )
    assert (
        terminal_query_state([{"retrieval_mode": "fallback"}])
        == QueryState.COMPLETED_WITH_ERRORS
    )
