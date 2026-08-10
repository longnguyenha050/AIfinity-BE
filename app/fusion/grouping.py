from pydantic import BaseModel

from app.fusion.rrf import FusedCandidate


class VideoGroup(BaseModel):
    video_id: str
    max_score: float
    video_score: float
    candidates: list[FusedCandidate]


def group_candidates_by_video(candidates: list[FusedCandidate]) -> list[VideoGroup]:
    """Group frame candidates by video_id and compute video-level relevance score."""
    video_map: dict[str, list[FusedCandidate]] = {}
    for cand in candidates:
        vid = cand.candidate.video_id
        if vid not in video_map:
            video_map[vid] = []
        video_map[vid].append(cand)

    groups: list[VideoGroup] = []
    for vid, cand_list in video_map.items():
        scores = [c.fused_score for c in cand_list]
        max_s = max(scores)
        # Bonus based on candidate density
        bonus = min(0.05, (len(cand_list) - 1) * 0.01)
        v_score = round(max_s + bonus, 6)

        groups.append(
            VideoGroup(
                video_id=vid,
                max_score=max_s,
                video_score=v_score,
                candidates=sorted(cand_list, key=lambda c: c.fused_score, reverse=True),
            )
        )

    groups.sort(key=lambda g: g.video_score, reverse=True)
    return groups
