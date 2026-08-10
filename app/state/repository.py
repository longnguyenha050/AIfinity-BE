import uuid
from datetime import datetime, timezone
from typing import Literal

from app.core.exceptions import AICBaseException
from app.domain.enums import QueryState
from app.state.machine import QueryStateMachine
from app.state.models import QueryStateRecord


class ConcurrencyError(AICBaseException):
    pass


class QueryNotFoundError(AICBaseException):
    pass


class QueryStateRepository:
    def __init__(self) -> None:
        self._records: dict[str, QueryStateRecord] = {}

    async def create_query(
        self, raw_query: str, mode: Literal["auto", "review"] = "auto"
    ) -> QueryStateRecord:
        query_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        record = QueryStateRecord(
            query_id=query_id,
            raw_query=raw_query,
            mode=mode,
            state=QueryState.CREATED,
            version=1,
            created_at=now,
            updated_at=now,
            audit_log=[
                {
                    "state": QueryState.CREATED.value,
                    "timestamp": now.isoformat(),
                    "action": "created",
                }
            ],
        )
        self._records[query_id] = record
        return record

    async def get_query(self, query_id: str) -> QueryStateRecord:
        if query_id not in self._records:
            raise QueryNotFoundError(f"Query ID '{query_id}' not found.")
        return self._records[query_id]

    async def update_state(
        self,
        query_id: str,
        target_state: QueryState,
        expected_version: int,
        action_note: str = "",
        **update_kwargs,
    ) -> QueryStateRecord:
        record = await self.get_query(query_id)

        if record.version != expected_version:
            raise ConcurrencyError(
                f"Version mismatch for query '{query_id}'. Expected {expected_version}, got {record.version}."
            )

        QueryStateMachine.validate_transition(record.state, target_state)

        now = datetime.now(timezone.utc)
        record.state = target_state
        record.version += 1
        record.updated_at = now

        for k, v in update_kwargs.items():
            if hasattr(record, k):
                setattr(record, k, v)

        record.audit_log.append(
            {
                "state": target_state.value,
                "timestamp": now.isoformat(),
                "action": action_note or f"transition_to_{target_state.value}",
                "version": record.version,
            }
        )

        self._records[query_id] = record
        return record
