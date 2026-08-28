from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextvars import ContextVar

import httpx
from openai import AsyncOpenAI

from app.core.config import settings
from app.core.constants import (
    DEFAULT_TOP_K_FUSION,
    DEFAULT_TOP_K_RERANK,
    DEFAULT_TOP_K_RETRIEVAL,
)
from app.domain.enums import TaskType
from app.domain.query import Language, ParsedQuery
from app.domain.result import KISResult, QAResult, TRAKEResult
from app.reranking.llm_text import TextLLMReranker
from app.reranking.orchestrator import RerankOrchestrator
from app.reranking.protocol import Reranker
from app.reranking.schemas import RerankMode
from app.retrieval.dataset_registry import DatasetRegistry
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.registry import RetrievalTrace
from app.retrieval.visual.qdrant_index import QdrantIndex
from app.workflow.kis import KISWorkflow
from app.workflow.qa import QAWorkflow
from app.workflow.trake import TRAKEWorkflow

WorkflowResult = KISResult | QAResult | TRAKEResult
WorkflowStageCallback = Callable[[str], Awaitable[None]]


class WorkflowRouter:
    """Deterministic task router dispatching to KIS, QA, or TRAKE workflow solvers."""

    def __init__(
        self,
        es_index: ElasticsearchIndex | None = None,
        qdrant_index: QdrantIndex | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: httpx.AsyncClient | None = None,
        reranker: Reranker | None = None,
        dataset_registry: DatasetRegistry | None = None,
    ):
        self._openai_client = openai_client
        # QA uses text-based reranking before sending images to QA VLM to avoid redundant vision tokens
        qa_reranker = (
            TextLLMReranker(client=openai_client)
            if settings.RERANK_MODE in {"vlm", "hybrid"}
            else reranker
        )
        languages: tuple[Language, ...] = (
            ("vi", "en") if dataset_registry is not None else ("vi",)
        )
        self._kis_workflows: dict[str, KISWorkflow] = {}
        self._qa_workflows: dict[str, QAWorkflow] = {}
        self._trake_workflows: dict[str, TRAKEWorkflow] = {}
        for language in languages:
            selected_es = (
                dataset_registry.get_es(language) if dataset_registry else es_index
            )
            selected_qdrant = (
                dataset_registry.get_qdrant(language)
                if dataset_registry
                else qdrant_index
            )
            self._kis_workflows[language] = KISWorkflow(
                es_index=selected_es,
                qdrant_index=selected_qdrant,
                openai_client=openai_client,
                http_client=http_client,
                reranker=reranker,
            )
            self._qa_workflows[language] = QAWorkflow(
                es_index=selected_es,
                qdrant_index=selected_qdrant,
                openai_client=openai_client,
                http_client=http_client,
                reranker=qa_reranker,
            )
            self._trake_workflows[language] = TRAKEWorkflow(
                es_index=selected_es,
                qdrant_index=selected_qdrant,
                openai_client=openai_client,
                http_client=http_client,
            )
        # Preserve the public attributes used by existing tests/integrations.
        self.kis_wf = self._kis_workflows["vi"]
        self.qa_wf = self._qa_workflows["vi"]
        self.trake_wf = self._trake_workflows["vi"]
        self._last_trace: ContextVar[RetrievalTrace | None] = ContextVar(
            "workflow_last_trace", default=None
        )
        self._last_candidate_counts: ContextVar[dict[str, int] | None] = ContextVar(
            "workflow_last_candidate_counts", default=None
        )

    @property
    def last_trace(self) -> RetrievalTrace | None:
        """Trace for the current async request, never another concurrent request."""
        return self._last_trace.get()

    @property
    def last_candidate_counts(self) -> dict[str, int] | None:
        """Candidate counts for the current async request, never another concurrent request."""
        return self._last_candidate_counts.get()

    async def execute_workflow(
        self,
        parsed: ParsedQuery,
        retrieval_top_k: int = DEFAULT_TOP_K_RETRIEVAL,
        fusion_top_k: int = DEFAULT_TOP_K_FUSION,
        rerank_top_k: int = DEFAULT_TOP_K_RERANK,
        qa_top_k: int = 3,
        rerank_mode: RerankMode | None = None,
        vlm_rerank_top_k: int | None = None,
        engine_top_ks: dict[str, int] | None = None,
        top_k: int | None = None,
        video_id: str | None = None,
        on_stage: WorkflowStageCallback | None = None,
    ) -> WorkflowResult:
        eff_retrieval = retrieval_top_k or top_k or DEFAULT_TOP_K_RETRIEVAL
        eff_fusion = min(eff_retrieval, fusion_top_k or DEFAULT_TOP_K_FUSION)
        eff_rerank = min(eff_fusion, rerank_top_k or DEFAULT_TOP_K_RERANK)
        eff_qa = min(eff_rerank, qa_top_k or 3)
        language = parsed.language
        kis_wf = self._kis_workflows.get(language, self.kis_wf)
        qa_wf = self._qa_workflows.get(language, self.qa_wf)
        trake_wf = self._trake_workflows.get(language, self.trake_wf)

        # The router is request-scoped. Select the UI-provided mode for this
        # execution without mutating process-wide settings.
        if rerank_mode is not None or vlm_rerank_top_k is not None:
            effective_mode = rerank_mode or settings.RERANK_MODE
            kis_wf.reranker = RerankOrchestrator(
                client=self._openai_client,
                mode=effective_mode,
                vlm_top_k=vlm_rerank_top_k,
            )
            qa_wf.reranker = (
                TextLLMReranker(client=self._openai_client)
                if effective_mode in {"vlm", "hybrid"}
                else RerankOrchestrator(client=self._openai_client, mode=effective_mode)
            )

        if parsed.task_type == TaskType.QA:
            qa_result = await qa_wf.execute(
                parsed,
                retrieval_top_k=eff_retrieval,
                fusion_top_k=eff_fusion,
                rerank_top_k=eff_rerank,
                qa_top_k=eff_qa,
                engine_top_ks=engine_top_ks,
                on_stage=on_stage,
            )
            self._last_trace.set(qa_wf.last_trace)
            return qa_result
        elif parsed.task_type == TaskType.TRAKE:
            trake_result = await trake_wf.execute(
                parsed,
                retrieval_top_k=eff_retrieval,
                fusion_top_k=eff_fusion,
                engine_top_ks=engine_top_ks,
                on_stage=on_stage,
            )
            self._last_trace.set(trake_wf.last_trace)
            return trake_result
        else:
            kis_result = await kis_wf.execute(
                parsed,
                retrieval_top_k=eff_retrieval,
                fusion_top_k=eff_fusion,
                rerank_top_k=eff_rerank,
                engine_top_ks=engine_top_ks,
                on_stage=on_stage,
                video_id=video_id,
            )
            self._last_trace.set(kis_wf.last_trace)
            self._last_candidate_counts.set(kis_wf.last_candidate_counts)
            return kis_result
