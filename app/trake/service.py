from app.domain.query import ParsedQuery
from app.domain.result import TRAKEResult
from app.fusion.grouping import group_candidates_by_video
from app.fusion.rrf import FusedCandidate, RRFFusion
from app.retrieval.registry import ParallelRetrievalRunner
from app.trake.temporal_dp import DynamicProgrammingTemporalAlignment


class TRAKEService:
    """TRAKE (Temporal Retrieval and Event Tracking) baseline solver."""

    def __init__(self, runner: ParallelRetrievalRunner | None = None):
        self.runner = runner or ParallelRetrievalRunner()
        self.fusion = RRFFusion()
        self.dp_aligner = DynamicProgrammingTemporalAlignment()

    async def solve_trake(
        self, parsed_query: ParsedQuery, event_candidates: list[FusedCandidate]
    ) -> TRAKEResult:
        if not event_candidates:
            return TRAKEResult(video_id="UNKNOWN", frame_ids=[])

        # Group candidates by video
        video_groups = group_candidates_by_video(event_candidates)
        best_video_id = video_groups[0].video_id if video_groups else "V001"

        # Filter candidates belonging to best video
        vid_candidates = [
            c for c in event_candidates if c.candidate.video_id == best_video_id
        ]
        vid_candidates.sort(key=lambda c: c.candidate.frame_id)

        # Break events into 3-4 sequential steps if events list is given
        events = parsed_query.events or ["event_1", "event_2", "event_3"]
        num_events = max(2, len(events))

        # Split video candidates into event steps for DP alignment
        chunk_size = max(1, len(vid_candidates) // num_events)
        step_candidates: list[list[FusedCandidate]] = []

        for i in range(num_events):
            start_idx = i * chunk_size
            end_idx = (
                (i + 1) * chunk_size if i < num_events - 1 else len(vid_candidates)
            )
            sub_list = vid_candidates[start_idx:end_idx]
            if not sub_list:
                sub_list = vid_candidates
            step_candidates.append(sub_list)

        aligned_frames = self.dp_aligner.align_events(step_candidates)

        return TRAKEResult(video_id=best_video_id, frame_ids=aligned_frames)
