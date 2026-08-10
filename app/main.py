from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import health, keyframes, queries, review, search
from app.core.config import settings
from app.core.exceptions import AICBaseException
from app.core.logging import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting AIC 2026 API in {settings.APP_ENV} mode")
    yield


app = FastAPI(
    title="AIC 2026 Retrieval API",
    version="0.1.0",
    description="MVP Retrieval Pipeline for AIC 2026",
    lifespan=lifespan,
)

# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global Exception Handler for domain exceptions
@app.exception_handler(AICBaseException)
async def aic_exception_handler(request: Request, exc: AICBaseException):
    logger.error(f"Domain exception on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc), "error_type": exc.__class__.__name__},
    )


app.include_router(health.router)
app.include_router(search.router, prefix="/api/v1")
app.include_router(queries.router, prefix="/api/v1")
app.include_router(keyframes.router, prefix="/api/v1")
app.include_router(review.router, prefix="/api/v1")
