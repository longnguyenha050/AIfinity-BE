from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.submission.frame_window import FpsMapError, load_fps_map

router = APIRouter()


@router.get("/fps-map")
async def get_fps_map():
    """Return the full fps map (1371 videos, fps + frame range per video)."""
    try:
        return load_fps_map()
    except FpsMapError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc