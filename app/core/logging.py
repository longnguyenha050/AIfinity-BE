import sys

from loguru import logger

from app.core.config import settings


def setup_logging():
    logger.remove()
    log_level = "DEBUG" if settings.APP_ENV == "dev" else "INFO"
    logger.add(
        sys.stdout,
        level=log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        serialize=(settings.APP_ENV == "production"),
    )


setup_logging()
