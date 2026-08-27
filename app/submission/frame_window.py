"""Frame-window generation for submissions.

Converts a user-chosen anchor (frame_id or timestamp) plus a ``k`` count into
a contiguous, ascending block of frame_ids for submission. Backed by the
precomputed ``fps_map.json`` (fps + frame range per video, verified against the
BTC keyframe CSVs).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

FPS_MAP_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "fps_map.json"
)

_MM_SS_RE = re.compile(r"^(\d+):([0-5]?\d)(?:\.(\d+))?$")
_SECONDS_RE = re.compile(r"^\d+(?:\.\d+)?$")


class FpsMapError(Exception):
    """Raised when the fps map is unavailable or a video is unknown."""


def load_fps_map() -> dict[str, dict[str, Any]]:
    """Return the full fps map {video_id: {fps, frame_min, frame_max, ...}}."""
    if not FPS_MAP_PATH.exists():
        raise FpsMapError(f"fps_map.json not found at {FPS_MAP_PATH}")
    return json.loads(FPS_MAP_PATH.read_text(encoding="utf-8"))


def get_video_fps(fps_map: dict[str, dict[str, Any]], video_id: str) -> dict[str, Any]:
    info = fps_map.get(video_id)
    if info is None:
        raise FpsMapError(
            f"Video '{video_id}' không có trong fps_map "
            f"(không có CSV BTC hoặc không có trong index)."
        )
    return info


def parse_seconds(text: str) -> float:
    """Parse '12:34', '12:34.5', '754', '754.5' → seconds."""
    text = text.strip()
    m = _MM_SS_RE.match(text)
    if m:
        minutes = int(m.group(1))
        seconds = int(m.group(2))
        fraction = float(f"0.{m.group(3)}") if m.group(3) else 0.0
        return minutes * 60 + seconds + fraction
    if _SECONDS_RE.match(text):
        return float(text)
    raise ValueError(
        f"Không parse được timestamp '{text}'. Dùng dạng giây (754) hoặc phút:giây (12:34)."
    )


def anchor_to_frame(
    fps_map: dict[str, dict[str, Any]], video_id: str, anchor: str | int
) -> int:
    """Resolve an anchor to a frame_id.

    Rules (consistent with the frontend generator):
    - int or bare digits "754"        → frame_id 754
    - "frame:754"                     → frame_id 754
    - "12:34" / "12:34.5" (mm:ss)     → timestamp, converted via fps
    - "754s"                          → timestamp in seconds, converted via fps
    The result is clamped into the video's frame range.
    """
    info = get_video_fps(fps_map, video_id)
    if isinstance(anchor, int):
        frame = anchor
    else:
        text = str(anchor).strip()
        lower = text.lower()
        if lower.startswith("frame:"):
            frame = int(text.split(":", 1)[1].strip())
        elif lower.endswith("s") and lower[:-1].replace(".", "", 1).isdigit():
            frame = round(parse_seconds(text[:-1]) * float(info["fps"]))
        elif ":" in text:
            frame = round(parse_seconds(text) * float(info["fps"]))
        else:
            frame = int(text)  # bare digits = frame_id
    return max(int(info["frame_min"]), min(int(info["frame_max"]), frame))


def forward_block(
    fps_map: dict[str, dict[str, Any]],
    video_id: str,
    anchor: str | int,
    k: int,
    before: int = 0,
) -> list[int]:
    """Contiguous ascending block ``[f0-before .. f0+k-1]`` of frame_ids.

    The anchor frame lands first in the returned list (position 1 → R@1),
    followed by the next frames of the event segment.
    """
    if k < 1:
        raise ValueError("k phải >= 1")
    if before < 0:
        raise ValueError("before phải >= 0")
    info = get_video_fps(fps_map, video_id)
    f0 = anchor_to_frame(fps_map, video_id, anchor)
    frame_max = int(info["frame_max"])
    start = max(int(info["frame_min"]), f0 - before)
    end = min(frame_max, f0 + k - 1)
    block = list(range(start, end + 1))
    if not block:
        raise ValueError(f"Block frame rỗng cho {video_id} (f0={f0}, k={k}).")
    return block
