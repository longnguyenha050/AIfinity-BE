# AIC 2026 Retrieval Pipeline MVP Implementation Plan

System pipeline for AIC 2026 challenge: Query Understanding -> Multi-engine Retrieval -> Fusion -> Reranking.

## Architectural Principles
* **Workflow-first:** Backend executes deterministic workflows, no unconstrained autonomous agents in MVP.
* **Canonical Data Contract:** All 5 retrieval engines return the unified `Candidate` schema.
* **Test-driven & Reproducible:** Full offline mock mode with static and deterministic hashed fixtures.

---

## Progress Overview

### Phase 0: Project Bootstrap & Infrastructure (Milestone 0) — [COMPLETED]
- [x] Initialized project with Python 3.10+, FastAPI, Pydantic v2, `pydantic-settings`.
- [x] Configured structured logging (`loguru`) and centralized `.env` configuration.
- [x] Added `pyproject.toml`, `.pre-commit-config.yaml`, and `.github/workflows/ci.yml`.
- [x] Verified `/health` endpoint and test suite setup (`pytest`, `ruff`, `mypy`).

### Phase 1: Canonical Domain Models & Contracts (Milestone 1) — [COMPLETED]
- [x] Defined `TaskType` (`KIS`, `QA`, `TRAKE`), `SearchEngineType`, and 12-state `QueryState`.
- [x] Implemented `Candidate` schema with deterministic SHA-256 ID generator and field validation (`rank >= 1`).
- [x] Implemented `ParsedQuery`, `EnhancedQuery`, `SearchStrategy`, and `OOVEntity`.
- [x] Implemented competition result contracts (`KISResult`, `QAResult`, `TRAKEResult`).
- [x] Added contract unit tests in `tests/unit/test_domain_models.py`.

### Phase 2: Query Understanding & HITL State Machine (Milestone 2) — [COMPLETED]
- [x] Prompt engineering for GPT-5.4-mini in `app/query_understanding/prompts.py` (Vietnamese & English support, engine routing rules, VLM rerank triggers).
- [x] Implemented `QueryUnderstandingService` with Pydantic structured output, low temperature (0.0), and 2-attempt retries.
- [x] Created `MockQueryUnderstandingService` with 20+ benchmark test fixtures and regex-based rule parser fallback.
- [x] Implemented `QueryStateMachine` transition validator and `QueryStateRepository` with optimistic concurrency control (versioning & audit timestamps).
- [x] Created HITL review HTTP endpoints (`POST /api/v1/queries`, `GET /api/v1/queries/{id}`, `PATCH /api/v1/queries/{id}/parsed-query`, `POST /api/v1/queries/{id}/approve-query`).

### Phase 3: Query Enhancement & OOV Detection (Milestone 3) — [COMPLETED]
- [x] Prompt engineering for Query Enhancement in `app/enhancement/prompts.py` enforcing strict max 3 variants rule and entity/color/count invariant preservation.
- [x] Implemented `EnhancementService` with LLM integration and `MockEnhancementService` fallback.
- [x] Implemented `OOVDetector` in `app/enhancement/oov.py` filtering common nouns vs landmark/brand/logo entities (e.g. Vinamilk, Samsung, Bitexco).
- [x] Implemented `GoogleImagesClient` in `app/enhancement/google_images.py` for optional reference image fetching (`GOOGLE_IMAGE_SEARCH_ENABLED`).
- [x] Added HITL enhancement review endpoints (`PATCH /api/v1/queries/{id}/enhancement` & `POST /api/v1/queries/{id}/approve-enhancement`).

### Phase 4: Parallel Multi-Engine Retrieval & Mock Fixtures (Milestone 4) — [COMPLETED]
- [x] Defined `RetrievalEngine(ABC)` async abstract base class with per-engine error isolation and latency instrumentation in `app/retrieval/base.py`.
- [x] Implemented `VisionTextEncoder` abstraction & `ClipEncoder` in `app/retrieval/visual/encoder.py`.
- [x] Implemented `FAISSIndex` wrapper in `app/retrieval/visual/faiss_index.py` mapping vector IDs to keyframe metadata with fallback safety.
- [x] Implemented 5 search engines: `VisualEngine`, `CaptionEngine`, `OCREngine`, `ASREngine`, and `ObjectEngine`.
- [x] Created static and deterministic hashed dynamic mock fixtures in `app/retrieval/mock/engine.py`.
- [x] Implemented `RetrievalTrace` and `ParallelRetrievalRunner` executing enabled search engines concurrently (`asyncio.gather`), with per-engine timeouts and error isolation in `app/retrieval/registry.py`.

### Phase 5: Fusion, Deduplication & Reranking (Milestone 5) — [COMPLETED]
- [x] Implemented `FusedCandidate` and `RRFFusion` ($k=60$) maintaining source rank & score component traces in `app/fusion/rrf.py`.
- [x] Implemented temporal near-duplicate keyframe deduplication and per-video candidate density capping (max 3/video) in `app/fusion/dedup.py`.
- [x] Implemented video-level grouping in `app/fusion/grouping.py`.
- [x] Implemented `Reranker(ABC)` interface, `VLMRelevanceScore`, and `RerankedCandidate` schemas in `app/reranking/`.
- [x] Implemented `GPT54MiniReranker` using weighted formula `final_score = (1 - w)*norm_rrf + w*vlm_score` ($w=0.75$).
- [x] Implemented deterministic `should_use_vlm` adaptive router in `app/reranking/router.py`.

### Phase 6: Task Workflows & End-to-End Evaluation (Milestone 6) — [COMPLETED]
- [x] Implemented `QAService` solver in `app/qa/service.py` evaluating top keyframe candidates against questions to yield exact short answers.
- [x] Implemented `DynamicProgrammingTemporalAlignment` solver ($DANTE$ paper algorithm) and `TRAKEService` in `app/trake/`.
- [x] Implemented task solvers: `KISWorkflow`, `QAWorkflow`, and `TRAKEWorkflow` in `app/workflow/`.
- [x] Implemented `WorkflowRouter` in `app/workflow/router.py` dispatching queries based on `TaskType`.
- [x] Implemented end-to-end main search endpoint `POST /api/v1/search` and debug trace endpoint `GET /api/v1/queries/{id}/trace`.
- [x] Created evaluation dataset `evaluation/datasets/benchmark.jsonl`, metric suite in `evaluation/retrieval_metrics.py` (Recall@K & MRR), and official `evaluation/aic_score.py`.
- [x] Added end-to-end integration tests in `tests/e2e/test_search_pipeline.py` (44 total tests passing across entire repo).
