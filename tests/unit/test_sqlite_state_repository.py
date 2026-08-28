from datetime import datetime, timedelta, timezone

import pytest

from app.domain.enums import QueryState
from app.domain.result import KISCandidate, KISResult
from app.state.repository import (
    ConcurrencyError,
    QueryNotFoundError,
    QueryStateRepository,
)


@pytest.mark.asyncio
async def test_sqlite_state_survives_repository_recreation(tmp_path):
    database_path = tmp_path / "state.db"
    first = QueryStateRepository(database_path=database_path)
    record = await first.create_query("red shirt", mode="review")
    await first.update_state(
        record.query_id, QueryState.QUERY_PARSED, expected_version=record.version
    )
    await first.close()

    second = QueryStateRepository(database_path=database_path)
    restored = await second.get_query(record.query_id)
    assert restored.raw_query == "red shirt"
    assert restored.state == QueryState.QUERY_PARSED
    assert restored.version == 2
    await second.close()


@pytest.mark.asyncio
async def test_sqlite_state_persists_dataset_language(tmp_path):
    database_path = tmp_path / "state.db"
    first = QueryStateRepository(database_path=database_path)
    record = await first.create_query("a cyclist", language="en")
    await first.close()

    second = QueryStateRepository(database_path=database_path)
    restored = await second.get_query(record.query_id)
    assert restored.language == "en"
    await second.close()


@pytest.mark.asyncio
async def test_sqlite_state_persists_independent_engine_limits(tmp_path):
    database_path = tmp_path / "state.db"
    first = QueryStateRepository(database_path=database_path)
    record = await first.create_query(
        "different limits",
        visual_top_k=11,
        caption_top_k=22,
        ocr_top_k=33,
        object_top_k=44,
    )
    await first.close()

    second = QueryStateRepository(database_path=database_path)
    restored = await second.get_query(record.query_id)
    assert (
        restored.visual_top_k,
        restored.caption_top_k,
        restored.ocr_top_k,
        restored.object_top_k,
    ) == (11, 22, 33, 44)
    await second.close()


@pytest.mark.asyncio
async def test_sqlite_state_uses_version_compare_and_swap(tmp_path):
    repo = QueryStateRepository(database_path=tmp_path / "state.db")
    record = await repo.create_query("test")
    await repo.update_state(
        record.query_id, QueryState.QUERY_PARSED, expected_version=1
    )

    with pytest.raises(ConcurrencyError):
        await repo.update_state(
            record.query_id, QueryState.PENDING_QUERY_REVIEW, expected_version=1
        )
    await repo.close()


@pytest.mark.asyncio
async def test_sqlite_state_expires_on_read(tmp_path):
    repo = QueryStateRepository(database_path=tmp_path / "state.db", ttl_seconds=1)
    record = await repo.create_query("test")
    conn = repo._require_connection()
    conn.execute(
        "UPDATE query_states SET expires_at = ? WHERE query_id = ?",
        (
            (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
            record.query_id,
        ),
    )
    conn.commit()

    with pytest.raises(QueryNotFoundError):
        await repo.get_query(record.query_id)
    await repo.close()


@pytest.mark.asyncio
async def test_terminal_state_is_retained_in_history_after_state_ttl(tmp_path):
    repo = QueryStateRepository(database_path=tmp_path / "state.db", ttl_seconds=1)
    record = await repo.create_query("keep this search")
    parsed = await repo.update_state(
        record.query_id, QueryState.QUERY_PARSED, expected_version=record.version
    )
    approved = await repo.update_state(
        parsed.query_id, QueryState.QUERY_APPROVED, expected_version=parsed.version
    )
    enhanced = await repo.update_state(
        approved.query_id, QueryState.ENHANCED, expected_version=approved.version
    )
    searching = await repo.update_state(
        enhanced.query_id, QueryState.SEARCHING, expected_version=enhanced.version
    )
    completed = await repo.update_state(
        searching.query_id,
        QueryState.COMPLETED,
        expected_version=searching.version,
        workflow_result=KISResult(
            query_id=searching.query_id,
            results=[KISCandidate(video_id="L01_V001", frame_id=505, score=0.9)],
        ),
    )
    assert completed.search_started_at is not None
    assert completed.search_completed_at is not None
    assert completed.search_duration_ms is not None
    assert completed.search_duration_ms >= 0
    assert completed.has_workflow_result is True

    conn = repo._require_connection()
    conn.execute(
        "UPDATE query_states SET expires_at = ? WHERE query_id = ?",
        (
            (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
            completed.query_id,
        ),
    )
    conn.commit()

    restored = await repo.get_query(completed.query_id)
    history = await repo.list_history()
    assert restored.state == QueryState.COMPLETED
    assert restored.query_id == completed.query_id
    assert restored.search_started_at == completed.search_started_at
    assert restored.search_completed_at == completed.search_completed_at
    assert restored.search_duration_ms == completed.search_duration_ms
    assert restored.workflow_result is not None
    assert restored.workflow_result.task_type.value == "KIS"
    assert [item.query_id for item in history] == [completed.query_id]
    assert history[0].has_workflow_result is True
    assert history[0].workflow_result is None
    await repo.close()
