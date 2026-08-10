class AICBaseException(Exception):
    """Base exception for AIC system"""


class QueryUnderstandingError(AICBaseException):
    """Error during query understanding phase"""


class RetrievalError(AICBaseException):
    """Error during retrieval phase"""


class RerankingError(AICBaseException):
    """Error during reranking phase"""
