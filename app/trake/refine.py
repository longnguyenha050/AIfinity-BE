"""Two-stage zoom frame refinement: fetch the real frames, ask WHERE exactly.

Everything upstream picks frames from indexed keyframes spaced seconds apart,
while TRAKE ground-truth windows are <10 frames (~0.3s) wide. The pixels in
between exist — in the source video, whose `watch_url` every Qdrant point
carries. For the chosen video only:

1. yt-dlp downloads JUST [t-4s, t+4s] around each event's coarse frame at
   360p (~1MB, seconds), ffmpeg explodes it into every real frame.
2. Stage 1: a 24-panel filmstrip of the section -> the VLM names the FIRST
   panel where the instant has occurred ("khoảnh khắc đầu tiên" is a
   judgment a vision model reading a temporal strip can make; embedding
   similarity cannot).
3. Stage 2: 13 CONSECUTIVE raw frames centred on that panel -> the VLM picks
   the exact frame. Mapped back via measured fps to an absolute frame id.

Validated live 27/8 before productizing: on L24_V030's gong strike the
stage-1 pick landed 2 frames from the manually verified contact frame.

Refinement is additive: the refined row becomes the video's primary with
tight hedges, the DP row stays right behind it — a wrong refinement cannot
lose what alignment already had. Verdicts and downloads are cached; failures
at any step degrade to the unrefined result, never error out.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from openai import AsyncOpenAI
from pydantic import BaseModel

from app.core.config import settings
from app.core.logging import logger
from app.retrieval.base import EngineTraceInfo
from app.trake import disk_cache
from app.trake.decomposer import TRAKEEvent

STAGE1_SYSTEM = """You locate a precise instant on a temporal filmstrip of a video section. Panels are numbered in time order.
Return RefinePick JSON: panel = the FIRST panel at which the described instant has ALREADY occurred (the earliest panel showing it done/happening), visible=false with panel=-1 if the instant never occurs in this strip. reason: one short phrase."""

STAGE2_SYSTEM = """You pinpoint an exact frame. The image shows CONSECUTIVE video frames, numbered in time order, a fraction of a second apart.
Return RefinePick JSON: panel = the FIRST frame at which the described instant has occurred. visible=false with panel=-1 only if none shows it. reason: one short phrase."""


class RefinePick(BaseModel):
    panel: int = -1
    visible: bool = False
    reason: str = ""


class RefinedEvent(BaseModel):
    frame_id: int
    pts: float
    stage1_panel: int
    stage2_panel: int
    reason: str = ""


#: (video_id, window, event text) -> RefinedEvent | None. Module level:
#: identical re-runs must return identical frames without re-downloading.
_REFINE_CACHE: dict[tuple, RefinedEvent | None] = {}
_REFINE_CACHE_MAX = 300

_SECTION_SECONDS = 4.0  # each side of the coarse moment
_STAGE1_PANELS = 24
_STAGE2_SPAN = 6  # frames each side of the stage-1 pick


def _download_section(
    watch_url: str, start: float, end: float, out_dir: Path
) -> Path | None:
    """Fetch one video section at <=360p; None on any failure."""
    out = out_dir / "seg.mp4"
    # Prefer the repo venv's yt-dlp; installs without a .venv use PATH.
    venv_ytdlp = Path(__file__).resolve().parents[2] / ".venv" / "bin" / "yt-dlp"
    ytdlp = str(venv_ytdlp) if venv_ytdlp.exists() else (
        shutil.which("yt-dlp") or "yt-dlp"
    )
    cmd = [
        ytdlp,
        "-q", "--no-warnings", "--js-runtimes", "node",
        # https-protocol formats only: m3u8 section downloads return a
        # 261-byte stub with rc=0 (measured 27/8) — silent garbage.
        "-f", (
            "bestvideo[height<=360][ext=mp4][protocol=https]"
            "/bestvideo[height<=480][protocol=https]"
        ),
        "--download-sections", f"*{start:.0f}-{end:.0f}",
        "--force-keyframes-at-cuts",
        "-o", str(out),
        watch_url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=90, check=False)
        if proc.returncode == 0 and out.exists() and out.stat().st_size > 10_000:
            return out
        logger.warning(
            f"refine: section download failed rc={proc.returncode} "
            f"{proc.stderr.decode(errors='ignore')[-160:]}"
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning(f"refine: yt-dlp error: {exc}")
    return None


def _explode_frames(section: Path) -> tuple[list[Path], float]:
    """All frames of the section plus the measured fps."""
    frames_dir = section.parent / "frames"
    frames_dir.mkdir(exist_ok=True)
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v",
             "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0",
             str(section)],
            capture_output=True, timeout=30, check=False,
        )
        num, _, den = probe.stdout.decode().strip().partition("/")
        fps = float(num) / float(den or 1)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(section),
             str(frames_dir / "f%04d.jpg")],
            capture_output=True, timeout=60, check=True,
        )
    except (subprocess.SubprocessError, ValueError, ZeroDivisionError) as exc:
        logger.warning(f"refine: frame explode failed: {exc}")
        return [], 25.0
    return sorted(frames_dir.glob("f*.jpg")), fps


def _compose(paths: list[Path], labels: list[str], cols: int) -> bytes:
    from PIL import Image, ImageDraw

    tile_w, tile_h, label_h = 320, 180, 16
    rows = -(-len(paths) // cols)
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), "black")
    draw = ImageDraw.Draw(sheet)
    for i, (path, label) in enumerate(zip(paths, labels)):
        x, y = (i % cols) * tile_w, (i // cols) * (tile_h + label_h)
        try:
            tile = Image.open(path).convert("RGB").resize((tile_w, tile_h))
            sheet.paste(tile, (x, y))
        except OSError:
            pass
        draw.text((x + 4, y + tile_h + 2), label, fill="yellow")
    out = io.BytesIO()
    sheet.save(out, format="JPEG", quality=85)
    return out.getvalue()


class FrameRefiner:
    """Per-event exact-frame refinement for one chosen video."""

    def __init__(self, client: AsyncOpenAI | None = None):
        self.client = client
        self.model = settings.AZURE_FOUNDRY_DEPLOYMENT
        self._last_trace: EngineTraceInfo | None = None

    async def _pick(self, system: str, instant: str, image: bytes) -> RefinePick:
        encoded = base64.b64encode(image).decode()
        request_options: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": f"Instant to locate: {instant}"},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{encoded}",
                        "detail": "high"}},
                ]},
            ],
            "response_format": RefinePick,
            "max_completion_tokens": 250,
            "timeout": 40.0,
        }
        if self.model.startswith("gpt-5"):
            request_options["reasoning_effort"] = "none"
        else:
            request_options["temperature"] = 0
        response = await self.client.beta.chat.completions.parse(
            **request_options  # type: ignore[arg-type]
        )
        pick = response.choices[0].message.parsed
        return pick if isinstance(pick, RefinePick) else RefinePick()

    async def _refine_one(
        self, watch_url: str, event: TRAKEEvent, coarse_pts: float
    ) -> RefinedEvent | None:
        start = max(0.0, coarse_pts - _SECTION_SECONDS)
        end = coarse_pts + _SECTION_SECONDS
        instant = f"'{event.vi}' (EN: {event.en})"

        with tempfile.TemporaryDirectory(prefix="trake_refine_") as tmp:
            tmp_path = Path(tmp)
            section = await asyncio.to_thread(
                _download_section, watch_url, start, end, tmp_path
            )
            if section is None:
                return None
            frames, fps = await asyncio.to_thread(_explode_frames, section)
            if len(frames) < _STAGE1_PANELS:
                return None

            # Stage 1: coarse strip over the whole section.
            picks = [
                int(i * (len(frames) - 1) / (_STAGE1_PANELS - 1))
                for i in range(_STAGE1_PANELS)
            ]
            labels = [
                f"panel {i + 1} | t={start + n / fps:.2f}s"
                for i, n in enumerate(picks)
            ]
            strip = _compose([frames[n] for n in picks], labels, cols=6)
            stage1 = await self._pick(STAGE1_SYSTEM, instant, strip)
            if not stage1.visible or not (1 <= stage1.panel <= _STAGE1_PANELS):
                return None
            centre = picks[stage1.panel - 1]

            # Stage 2: consecutive frames around the stage-1 panel.
            lo = max(0, centre - _STAGE2_SPAN)
            hi = min(len(frames) - 1, centre + _STAGE2_SPAN)
            window = list(range(lo, hi + 1))
            labels = [f"frame {i + 1}" for i in range(len(window))]
            strip2 = _compose([frames[n] for n in window], labels, cols=5)
            stage2 = await self._pick(STAGE2_SYSTEM, instant, strip2)
            chosen = (
                window[stage2.panel - 1]
                if stage2.visible and 1 <= stage2.panel <= len(window)
                else centre
            )

            pts = start + chosen / fps
            return RefinedEvent(
                frame_id=round(pts * fps),
                pts=pts,
                stage1_panel=stage1.panel,
                stage2_panel=stage2.panel,
                reason=stage2.reason or stage1.reason,
            )

    async def refine_video(
        self,
        video_id: str,
        watch_url: str | None,
        events: list[TRAKEEvent],
        coarse_pts: list[float],
    ) -> list[RefinedEvent | None]:
        """Refine every event of one video; None entries keep the DP frame."""
        if (
            not self.client
            or not watch_url
            or not shutil.which("ffmpeg")
            or len(events) != len(coarse_pts)
        ):
            self._last_trace = EngineTraceInfo(
                engine="trake_refine",
                retrieval_mode="disabled",
                fallback_reason="needs LLM client, watch_url and ffmpeg",
            )
            return [None] * len(events)

        results: list[RefinedEvent | None] = []
        for event, pts in zip(events, coarse_pts):
            key = (video_id, round(pts), event.vi)
            if key not in _REFINE_CACHE:
                stored = disk_cache.get("refine", key)
                if stored is not None:
                    _REFINE_CACHE[key] = (
                        RefinedEvent(**stored["value"]) if stored.get("value") else None
                    )
            if key in _REFINE_CACHE:
                results.append(_REFINE_CACHE[key])
                continue
            try:
                refined = await self._refine_one(watch_url, event, pts)
            except Exception as exc:  # noqa: BLE001 - refinement is advisory
                logger.warning(f"refine: event failed ({event.vi[:40]}): {exc}")
                refined = None
            if len(_REFINE_CACHE) >= _REFINE_CACHE_MAX:
                _REFINE_CACHE.pop(next(iter(_REFINE_CACHE)))
            _REFINE_CACHE[key] = refined
            disk_cache.put(
                "refine",
                key,
                {"value": refined.model_dump() if refined else None},
            )
            results.append(refined)

        refined_count = sum(1 for r in results if r is not None)
        self._last_trace = EngineTraceInfo(
            engine="trake_refine",
            retrieval_mode="live" if refined_count else "empty_result",
            database=f"llm:{self.model}+yt-dlp",
            result_count=refined_count,
            query_used=json.dumps(
                [r.frame_id if r else None for r in results]
            ),
        )
        return results
