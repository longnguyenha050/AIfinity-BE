from enum import Enum


class TaskType(str, Enum):
    KIS = "KIS"
    QA = "QA"
    TRAKE = "TRAKE"


class SearchEngineType(str, Enum):
    VISUAL = "visual"
    OCR = "ocr"
    ASR = "asr"
    CAPTION = "caption"
    OBJECT = "object"


class QueryState(str, Enum):
    CREATED = "CREATED"
    QUERY_PARSED = "QUERY_PARSED"
    PENDING_QUERY_REVIEW = "PENDING_QUERY_REVIEW"
    QUERY_APPROVED = "QUERY_APPROVED"
    ENHANCED = "ENHANCED"
    PENDING_ENHANCEMENT_REVIEW = "PENDING_ENHANCEMENT_REVIEW"
    SEARCHING = "SEARCHING"
    FUSING = "FUSING"
    RERANKING = "RERANKING"
    ANSWERING = "ANSWERING"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_ERRORS = "COMPLETED_WITH_ERRORS"
    FAILED = "FAILED"
