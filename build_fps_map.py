"""Build fps_map.json: fps per video from BTC map-keyframes CSVs, validated
against the live Qdrant/Elasticsearch indexes.

Strategy
- Source of truth: BTC `map-keyframes/{video}.csv` (authoritative fps + frame_idx).
- Validation: ONE pass over the whole Qdrant collection (paginated scroll,
  projection of video_id/pts_time/frame_id), grouped by video in Python, then
  per-video fps + frame_id agreement compared to the CSV.
- Output:
    backend/data/fps_map.json        — {video_id: {fps, frame_min, frame_max,
                                       n_keyframes, source, qdrant_verified}}
    backend/data/fps_mismatches.json — videos where Qdrant disagrees with CSV

Run:  python build_fps_map.py [--engine qdrant|es]   (default qdrant)
"""

import argparse
import asyncio
import csv
import json
import statistics
from pathlib import Path

from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.visual.qdrant_index import QdrantIndex

MAP_DIR = Path("D:/PROJECTS/AIC_MVP/map-keyframes-aic25-b1/map-keyframes")
OUT_DIR = Path("backend/data") if Path("backend").exists() else Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FPS_MAP_PATH = OUT_DIR / "fps_map.json"
MISMATCH_PATH = OUT_DIR / "fps_mismatches.json"


def read_csv_base() -> dict[str, dict]:
    """video_id -> {fps, frame_min, frame_max, n_keyframes} from BTC CSVs."""
    base: dict[str, dict] = {}
    for path in MAP_DIR.glob("L*.csv"):
        video_id = path.stem
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        fps_set = {float(r["fps"]) for r in rows}
        frames = [int(r["frame_idx"]) for r in rows]
        base[video_id] = {
            "fps": max(fps_set),  # constant per video; take the value
            "frame_min": min(frames),
            "frame_max": max(frames),
            "n_keyframes": len(rows),
            "source": "btc",
        }
    return base


async def scan_qdrant() -> dict[str, list[tuple[float, int]]]:
    """One paginated scroll over the whole collection, grouped by video."""
    qi = QdrantIndex()
    by_video: dict[str, list[tuple[float, int]]] = {}
    offset: str | None = None
    endpoint = f"/collections/{qi.collection_name}/points/scroll"
    total = 0
    while True:
        body = {
            "limit": 1000,
            "with_payload": ["video_id", "pts_time", "frame_id"],
            "with_vector": False,
        }
        if offset:
            body["offset"] = offset
        data = await qi._post(endpoint, body)
        result = data.get("result", {})
        points = result.get("points", []) if isinstance(result, dict) else []
        for p in points:
            payload = p.get("payload", {})
            vid = payload.get("video_id")
            pts = payload.get("pts_time")
            fid = payload.get("frame_id")
            if vid and pts is not None and fid is not None:
                by_video.setdefault(vid, []).append((float(pts), int(fid)))
        total += len(points)
        next_offset = result.get("next_page_offset")
        if not points or next_offset is None:
            break
        offset = next_offset
    print(f"qdrant scan: {total} points, {len(by_video)} videos")
    return by_video


async def scan_es() -> dict[str, list[tuple[float, int]]]:
    """One paginated search over the whole extracts index, grouped by video."""
    es = ElasticsearchIndex()
    by_video: dict[str, list[tuple[float, int]]] = {}
    search_after: list | None = None
    total = 0
    try:
        while True:
            body = {
                "_source": ["video_id", "pts_time", "frame_id"],
                "size": 10000,
                "sort": [{"frame_id": "asc"}],
                "track_total_hits": False,
            }
            if search_after:
                body["search_after"] = search_after
            resp = await es._client.search(index=es.index_name, body=body)
            hits = resp.get("hits", {}).get("hits", [])
            if not hits:
                break
            for h in hits:
                src = h.get("_source", {})
                vid = src.get("video_id")
                pts = src.get("pts_time")
                fid = src.get("frame_id")
                if vid and pts is not None and fid is not None:
                    by_video.setdefault(vid, []).append((float(pts), int(fid)))
            total += len(hits)
            last = hits[-1]
            search_after = last.get("sort")
            if not search_after or len(hits) < 10000:
                break
    finally:
        await es.close()
    print(f"es scan: {total} points, {len(by_video)} videos")
    return by_video


def fps_of(pairs: list[tuple[float, int]]):
    pairs_sorted = sorted(pairs)
    slopes = []
    for i in range(1, len(pairs_sorted)):
        dt = pairs_sorted[i][0] - pairs_sorted[i - 1][0]
        df = pairs_sorted[i][1] - pairs_sorted[i - 1][1]
        if dt > 0 and df > 0:
            slopes.append(df / dt)
    return statistics.median(slopes) if slopes else 0.0


def build(base: dict[str, dict], by_video: dict[str, list[tuple[float, int]]], engine: str):
    mismatches: dict[str, dict] = {}
    for video_id, info in base.items():
        db_pairs = by_video.get(video_id)
        if not db_pairs:
            info[f"{engine}_verified"] = False
            info[f"{engine}_reason"] = "missing_in_index"
            continue
        db_fps = fps_of(db_pairs)
        csv_fps = info["fps"]
        # frame_id agreement: every pts_time present in both must map to the
        # same frame_id as the CSV.
        csv_pts = {}
        path = MAP_DIR / f"{video_id}.csv"
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                csv_pts[round(float(row["pts_time"]), 4)] = int(row["frame_idx"])
        checked = agree = 0
        for pts, fid in db_pairs:
            key = round(pts, 4)
            if key in csv_pts:
                checked += 1
                if csv_pts[key] == fid:
                    agree += 1
        fps_ok = abs(db_fps - csv_fps) < 0.01
        frame_ok = checked > 0 and agree == checked
        verified = fps_ok and frame_ok
        info[f"{engine}_verified"] = verified
        info[f"{engine}_fps"] = round(db_fps, 2)
        info[f"{engine}_frame_match"] = f"{agree}/{checked}"
        if not verified:
            mismatches[video_id] = {
                "csv_fps": csv_fps,
                f"{engine}_fps": round(db_fps, 2),
                "frame_match": f"{agree}/{checked}",
                "n_db": len(db_pairs),
            }
    # Videos present in the index but without a BTC CSV (e.g. batch-2): compute
    # fps directly from the index so the map covers EVERY video.
    added = 0
    for video_id, db_pairs in by_video.items():
        if video_id in base:
            continue
        fps = fps_of(db_pairs)
        if fps <= 0:
            continue
        frames = sorted(f for _, f in db_pairs)
        base[video_id] = {
            "fps": round(fps, 2),
            "frame_min": frames[0],
            "frame_max": frames[-1],
            "n_keyframes": len(frames),
            "source": engine,
            f"{engine}_fps": round(fps, 2),
        }
        added += 1
    print(
        f"verified: {sum(1 for v in base.values() if v.get(f'{engine}_verified'))}/"
        f"{sum(1 for v in base.values() if v.get('source') == 'btc')}  "
        f"mismatches: {len(mismatches)}  added_from_index: {added}  total: {len(base)}"
    )
    return mismatches


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["qdrant", "es"], default="qdrant")
    args = parser.parse_args()

    print("reading BTC CSVs...")
    base = read_csv_base()
    print(f"  {len(base)} videos from CSVs")

    if args.engine == "qdrant":
        by_video = await scan_qdrant()
    else:
        by_video = await scan_es()

    mismatches = build(base, by_video, args.engine)

    FPS_MAP_PATH.write_text(
        json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    MISMATCH_PATH.write_text(
        json.dumps(mismatches, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {FPS_MAP_PATH}")
    print(f"wrote {MISMATCH_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
