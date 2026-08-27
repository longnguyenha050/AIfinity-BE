from __future__ import annotations

import asyncio
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from app.core.config import settings
from app.core.exceptions import AICBaseException
from app.domain.enums import QueryState, TaskType
from app.domain.query import Language
from app.state.machine import QueryStateMachine
from app.state.models import QueryStateRecord


class ConcurrencyError(AICBaseException):
    pass


class QueryNotFoundError(AICBaseException):
    pass


class QueryStateRepository:
    """Durable, single-node query state storage backed by SQLite.

    This replaces the former Redis/in-memory fallback without changing the
    workflow-facing API. SQLite WAL plus a conditional version update provides
    safe optimistic concurrency for the MVP's single backend process.
    """

    def __init__(
        self,
        database_path: str | Path | None = None,
        ttl_seconds: int | None = None,
    ) -> None:
        self.database_path = Path(database_path or settings.STATE_DATABASE_PATH)
        self.ttl_seconds = (
            settings.QUERY_STATE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
        )
        self._connection: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        async with self._lock:
            if self._connection is not None:
                return
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(
                self.database_path, check_same_thread=False
            )
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA busy_timeout=5000")
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS query_states (
                    query_id TEXT PRIMARY KEY,
                    raw_query TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    task_type TEXT,
                    state TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    retrieval_top_k INTEGER,
                    visual_top_k INTEGER,
                    caption_top_k INTEGER,
                    ocr_top_k INTEGER,
                    object_top_k INTEGER,
                    fusion_top_k INTEGER,
                    rerank_top_k INTEGER,
                    vlm_rerank_top_k INTEGER,
                    qa_top_k INTEGER,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT
                )
                """
            )
            existing_columns = {
                row["name"]
                for row in self._connection.execute("PRAGMA table_info(query_states)")
            }
            for column in (
                "visual_top_k",
                "caption_top_k",
                "ocr_top_k",
                "object_top_k",
                "vlm_rerank_top_k",
            ):
                if column not in existing_columns:
                    self._connection.execute(
                        f"ALTER TABLE query_states ADD COLUMN {column} INTEGER"
                    )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_query_states_expires_at "
                "ON query_states (expires_at)"
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS query_history (
                    query_id TEXT PRIMARY KEY,
                    raw_query TEXT NOT NULL,
                    state TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_query_history_completed_at "
                "ON query_history (completed_at DESC)"
            )
            self._connection.commit()
            self._delete_expired_locked()

    async def close(self) -> None:
        async with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    async def create_query(
        self,
        raw_query: str,
        language: Language = "vi",
        mode: Literal["auto", "review"] = "auto",
        task_type: TaskType | str | None = None,
        rerank_mode: Literal["off", "text", "vlm", "hybrid"] | None = None,
        retrieval_top_k: int | None = None,
        visual_top_k: int | None = None,
        caption_top_k: int | None = None,
        ocr_top_k: int | None = None,
        object_top_k: int | None = None,
        fusion_top_k: int | None = None,
        rerank_top_k: int | None = None,
        vlm_rerank_top_k: int | None = None,
        qa_top_k: int | None = None,
    ) -> QueryStateRecord:
        await self.initialize()
        now = datetime.now(timezone.utc)
        record = QueryStateRecord(
            query_id=str(uuid.uuid4()),
            raw_query=raw_query,
            language=language,
            mode=mode,
            task_type=task_type,
            rerank_mode=rerank_mode,
            retrieval_top_k=retrieval_top_k,
            visual_top_k=visual_top_k,
            caption_top_k=caption_top_k,
            ocr_top_k=ocr_top_k,
            object_top_k=object_top_k,
            fusion_top_k=fusion_top_k,
            rerank_top_k=rerank_top_k,
            vlm_rerank_top_k=vlm_rerank_top_k,
            qa_top_k=qa_top_k,
            state=QueryState.CREATED,
            version=1,
            created_at=now,
            updated_at=now,
            audit_log=[
                {
                    "state": QueryState.CREATED.value,
                    "timestamp": now.isoformat(),
                    "action": "created",
                    "version": 1,
                }
            ],
        )
        async with self._lock:
            conn = self._require_connection()
            conn.execute(
                """INSERT INTO query_states (
                    query_id, raw_query, mode, task_type, state, version,
                    retrieval_top_k, visual_top_k, caption_top_k, ocr_top_k,
                    object_top_k, fusion_top_k, rerank_top_k, vlm_rerank_top_k,
                    qa_top_k,
                    payload_json, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                self._row_values(record),
            )
            conn.commit()
        return record

    async def get_query(self, query_id: str) -> QueryStateRecord:
        await self.initialize()
        async with self._lock:
            conn = self._require_connection()
            row = conn.execute(
                "SELECT payload_json, expires_at FROM query_states WHERE query_id = ?",
                (query_id,),
            ).fetchone()
            if row is not None and self._is_expired(row["expires_at"]):
                conn.execute("DELETE FROM query_states WHERE query_id = ?", (query_id,))
                conn.commit()
                row = None
            if row is not None:
                return QueryStateRecord.model_validate_json(row["payload_json"])

            history_row = conn.execute(
                "SELECT payload_json FROM query_history WHERE query_id = ?", (query_id,)
            ).fetchone()
            if history_row is not None:
                return QueryStateRecord.model_validate_json(history_row["payload_json"])
            raise QueryNotFoundError(f"Query ID '{query_id}' not found.")

    async def list_history(self, limit: int = 50) -> list[QueryStateRecord]:
        """Return terminal query snapshots newest first; history has no TTL."""
        await self.initialize()
        safe_limit = max(1, min(limit, 200))
        async with self._lock:
            rows = (
                self._require_connection()
                .execute(
                    "SELECT payload_json FROM query_history ORDER BY completed_at DESC LIMIT ?",
                    (safe_limit,),
                )
                .fetchall()
            )
            records: list[QueryStateRecord] = []
            for row in rows:
                record = QueryStateRecord.model_validate_json(row["payload_json"])
                records.append(
                    record.model_copy(
                        update={
                            "has_workflow_result": record.workflow_result is not None,
                            "workflow_result": None,
                        }
                    )
                )
            return records

    async def update_state(
        self,
        query_id: str,
        target_state: QueryState,
        expected_version: int,
        action_note: str = "",
        **update_kwargs: Any,
    ) -> QueryStateRecord:
        await self.initialize()
        async with self._lock:
            conn = self._require_connection()
            row = conn.execute(
                "SELECT payload_json, expires_at FROM query_states WHERE query_id = ?",
                (query_id,),
            ).fetchone()
            if row is None or self._is_expired(row["expires_at"]):
                if row is not None:
                    conn.execute(
                        "DELETE FROM query_states WHERE query_id = ?", (query_id,)
                    )
                    conn.commit()
                raise QueryNotFoundError(f"Query ID '{query_id}' not found.")

            record = QueryStateRecord.model_validate_json(row["payload_json"])
            if record.version != expected_version:
                raise ConcurrencyError(
                    f"Version mismatch for query '{query_id}'. Expected "
                    f"{expected_version}, got {record.version}."
                )
            QueryStateMachine.validate_transition(record.state, target_state)

            now = datetime.now(timezone.utc)
            record.state = target_state
            record.version += 1
            record.updated_at = now
            if (
                target_state == QueryState.SEARCHING
                and record.search_started_at is None
            ):
                record.search_started_at = now
            if target_state in (
                QueryState.COMPLETED,
                QueryState.COMPLETED_WITH_ERRORS,
                QueryState.FAILED,
            ):
                record.search_completed_at = now
                if record.search_started_at is not None:
                    record.search_duration_ms = round(
                        (now - record.search_started_at).total_seconds() * 1000,
                        3,
                    )
            for key, value in update_kwargs.items():
                if hasattr(record, key):
                    setattr(record, key, value)
            if "workflow_result" in update_kwargs:
                record.has_workflow_result = (
                    update_kwargs["workflow_result"] is not None
                )

            from app.telemetry.token_usage import compute_token_usage_summary
            if record.parsed_query is not None or record.engine_traces:
                record.token_usage = compute_token_usage_summary(
                    parsed_query=record.parsed_query,
                    engine_traces=record.engine_traces,
                )
                if record.workflow_result is not None and hasattr(record.workflow_result, "token_usage"):
                    record.workflow_result.token_usage = record.token_usage
            record.audit_log.append(
                {
                    "state": target_state.value,
                    "timestamp": now.isoformat(),
                    "action": action_note or f"transition_to_{target_state.value}",
                    "version": record.version,
                }
            )

            cursor = conn.execute(
                """UPDATE query_states SET
                    raw_query = ?, mode = ?, task_type = ?, state = ?, version = ?,
                    retrieval_top_k = ?, visual_top_k = ?, caption_top_k = ?,
                    ocr_top_k = ?, object_top_k = ?, fusion_top_k = ?,
                    rerank_top_k = ?, vlm_rerank_top_k = ?, qa_top_k = ?,
                    payload_json = ?, updated_at = ?, expires_at = ?
                WHERE query_id = ? AND version = ?""",
                (
                    *self._row_values(record, include_created=False),
                    query_id,
                    expected_version,
                ),
            )
            if cursor.rowcount != 1:
                conn.rollback()
                raise ConcurrencyError(
                    f"Concurrent update conflict for query '{query_id}'."
                )
            if target_state in (
                QueryState.COMPLETED,
                QueryState.COMPLETED_WITH_ERRORS,
                QueryState.FAILED,
            ):
                conn.execute(
                    """INSERT INTO query_history (
                        query_id, raw_query, state, payload_json, created_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(query_id) DO UPDATE SET
                        raw_query = excluded.raw_query,
                        state = excluded.state,
                        payload_json = excluded.payload_json,
                        completed_at = excluded.completed_at""",
                    (
                        record.query_id,
                        record.raw_query,
                        record.state.value,
                        record.model_dump_json(),
                        record.created_at.isoformat(),
                        record.updated_at.isoformat(),
                    ),
                )
            conn.commit()
            return record

    def _row_values(
        self, record: QueryStateRecord, *, include_created: bool = True
    ) -> tuple[Any, ...]:
        expires_at = (
            (record.updated_at + timedelta(seconds=self.ttl_seconds)).isoformat()
            if self.ttl_seconds > 0
            else None
        )
        task_type = (
            record.task_type.value
            if isinstance(record.task_type, TaskType)
            else record.task_type
        )
        values: tuple[Any, ...] = (
            record.raw_query,
            record.mode,
            task_type,
            record.state.value,
            record.version,
            record.retrieval_top_k,
            record.visual_top_k,
            record.caption_top_k,
            record.ocr_top_k,
            record.object_top_k,
            record.fusion_top_k,
            record.rerank_top_k,
            record.vlm_rerank_top_k,
            record.qa_top_k,
            record.model_dump_json(),
            record.updated_at.isoformat(),
            expires_at,
        )
        if include_created:
            return (
                record.query_id,
                *values[:14],
                values[14],
                record.created_at.isoformat(),
                *values[15:],
            )
        return values

    def _delete_expired_locked(self) -> None:
        conn = self._require_connection()
        conn.execute(
            "DELETE FROM query_states WHERE expires_at IS NOT NULL AND expires_at <= ?",
            (datetime.now(timezone.utc).isoformat(),),
        )
        conn.commit()

    @staticmethod
    def _is_expired(expires_at: str | None) -> bool:
        return bool(
            expires_at
            and datetime.fromisoformat(expires_at) <= datetime.now(timezone.utc)
        )

    def _require_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("QueryStateRepository has not been initialized")
        return self._connection
