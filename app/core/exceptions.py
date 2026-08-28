class AICBaseException(Exception):
    """Base exception for AIC system"""


class QueryUnderstandingError(AICBaseException):
    """Error during query understanding phase"""


class RetrievalError(AICBaseException):
    """Error during retrieval phase"""


class RerankingError(AICBaseException):
    """Error during reranking phase"""


class ImageValidationError(AICBaseException):
    """Base error for image search input validation."""


class ImageTooLargeError(ImageValidationError):
    """Uploaded image exceeds max allowed size or pixel count."""


class UnsupportedImageFormatError(ImageValidationError):
    """Uploaded image format is not supported."""


class CorruptedImageError(ImageValidationError):
    """Uploaded image cannot be decoded or is corrupted."""
