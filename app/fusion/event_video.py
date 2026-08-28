from __future__ import annotations

from collections import defaultdict
from itertools import pairwise

from app.domain.query import EventQuery
from app.fusion.rrf import FusedCandidate


def aggregate_event_candidates(
    event_results: list[tuple[EventQuery, list[FusedCandidate]]],
    top_k: int,
) -> list[FusedCandidate]:
    """Merge exact frame hits and rank videos by event coverage and chronology."""
    if not event_results:
        return []

    total_events = len(event_results)
    frame_map: dict[tuple[str, int], dict] = {}
    video_best: dict[str, dict[str, tuple[float, float | None]]] = defaultdict(dict)

    for event, candidates in event_results:
        max_score = max((item.fused_score for item in candidates), default=0.0) or 1.0
        for item in candidates:
            normalized = item.fused_score / max_score
            candidate = item.candidate
            timestamp = candidate.timestamp
            if timestamp is None:
                raw_timestamp = candidate.metadata.get("pts_time")
                timestamp = float(raw_timestamp) if isinstance(raw_timestamp, (int, float)) else None

            current_best = video_best[candidate.video_id].get(event.event_id)
            if current_best is None or normalized > current_best[0]:
                video_best[candidate.video_id][event.event_id] = (normalized, timestamp)

            key = (candidate.video_id, candidate.frame_id)
            entry = frame_map.setdefault(
                key,
                {
                    "candidate": candidate.model_copy(deep=True),
                    "event_scores": {},
                    "source_ranks": {},
                    "source_scores": {},
                },
            )
            entry["event_scores"][event.event_id] = max(
                normalized, entry["event_scores"].get(event.event_id, 0.0)
            )
            entry["source_ranks"].update(
                {f"{event.event_id}:{source}": rank for source, rank in item.source_ranks.items()}
            )
            entry["source_scores"].update(
                {f"{event.event_id}:{source}": score for source, score in item.source_scores.items()}
            )

    video_metrics: dict[str, tuple[float, float, bool]] = {}
    ordered_events = [event for event, _ in sorted(event_results, key=lambda pair: pair[0].order)]
    for video_id, matches in video_best.items():
        coverage = len(matches) / total_events
        mean_score = sum(score for score, _ in matches.values()) / len(matches)
        ordered_timestamps: list[float] = []
        for event in ordered_events:
            match = matches.get(event.event_id)
            if match is not None and match[1] is not None:
                ordered_timestamps.append(match[1])
        temporal_match = len(ordered_timestamps) < 2 or all(
            left <= right for left, right in pairwise(ordered_timestamps)
        )
        temporal_score = 1.0 if temporal_match else 0.0
        video_score = 0.5 * coverage + 0.35 * mean_score + 0.15 * temporal_score
        video_metrics[video_id] = (video_score, coverage, temporal_match)

    output: list[FusedCandidate] = []
    event_labels = {event.event_id: event.raw_event for event, _ in event_results}
    anchor_ids = {event.event_id for event, _ in event_results if event.is_anchor}
    for entry in frame_map.values():
        candidate = entry["candidate"]
        event_scores = entry["event_scores"]
        matched_events = [
            event.event_id for event in ordered_events if event.event_id in event_scores
        ]
        video_score, coverage, temporal_match = video_metrics[candidate.video_id]
        candidate.metadata.update(
            {
                "matched_events": matched_events,
                "event_scores": event_scores,
                "event_labels": event_labels,
                "event_coverage": coverage,
                "event_count": total_events,
                "video_score": round(video_score, 6),
                "temporal_match": temporal_match,
                "is_anchor_event": bool(anchor_ids.intersection(matched_events)),
            }
        )
        frame_score = max(event_scores.values())
        output.append(
            FusedCandidate(
                candidate=candidate,
                fused_score=round(0.65 * frame_score + 0.35 * video_score, 6),
                source_ranks=entry["source_ranks"],
                source_scores=entry["source_scores"],
            )
        )

    output.sort(
        key=lambda item: (
            item.candidate.metadata["video_score"],
            item.fused_score,
        ),
        reverse=True,
    )
    return output[:top_k]
