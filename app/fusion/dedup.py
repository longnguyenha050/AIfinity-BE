from app.fusion.rrf import FusedCandidate


def dedup_candidates(
    candidates: list[FusedCandidate], frame_threshold: int = 25, max_per_video: int = 3
) -> list[FusedCandidate]:
    """Remove near-duplicate keyframes (within temporal frame threshold) and cap per-video diversity."""
    deduped: list[FusedCandidate] = []
    video_counts: dict[str, int] = {}

    # Sort by fused_score descending first
    sorted_candidates = sorted(candidates, key=lambda c: c.fused_score, reverse=True)

    for item in sorted_candidates:
        vid = item.candidate.video_id
        fid = item.candidate.frame_id

        # Check max candidates per video
        if video_counts.get(vid, 0) >= max_per_video:
            continue

        # Check temporal near-duplicate within already accepted candidates for this video
        is_duplicate = False
        for accepted in deduped:
            if (
                accepted.candidate.video_id == vid
                and abs(accepted.candidate.frame_id - fid) < frame_threshold
            ):
                is_duplicate = True
                break

        if not is_duplicate:
            deduped.append(item)
            video_counts[vid] = video_counts.get(vid, 0) + 1

    return deduped
