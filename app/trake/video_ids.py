"""Video-id normalization, scoped to TRAKE.

The split L26 packs (Keyframes_L26_a..e) leaked their part letter into some
indexed ids ("L26e_V416"), while the organizer id is strictly
`L{batch:02d}_V{video:03d}`. Two consequences:

* a submitted row carrying the letter scores as WRONG VIDEO (0 for the whole
  TRAKE row, every event);
* voting keyed on video_id fails to merge Qdrant evidence (clean ids) with
  Elasticsearch evidence (leaked ids) for the same video.

Applied inside the TRAKE pipeline only, so `app/domain/candidate.py` — which
every task shares — stays untouched. The permanent fix belongs in the index.
"""

from __future__ import annotations

import re

from app.domain.candidate import Candidate
from app.fusion.rrf import FusedCandidate
from app.retrieval.registry import RetrievalTrace

_PART_SUFFIX_REGEX = re.compile(r"^(L\d{2})[a-z]_(V\d+)$")


def normalize_video_id(video_id: str) -> str:
    """'L26e_V416' -> 'L26_V416'; anything else is returned unchanged."""
    return _PART_SUFFIX_REGEX.sub(r"\1_\2", video_id)


def normalize_pool(pool: list[FusedCandidate]) -> list[FusedCandidate]:
    """Return the pool with every candidate's video_id normalized."""
    normalized: list[FusedCandidate] = []
    for item in pool:
        clean = normalize_video_id(item.candidate.video_id)
        if clean == item.candidate.video_id:
            normalized.append(item)
            continue
        candidate: Candidate = item.candidate.model_copy(
            update={"video_id": clean}
        )
        normalized.append(item.model_copy(update={"candidate": candidate}))
    return normalized


def normalize_trace(trace: RetrievalTrace) -> RetrievalTrace:
    """Normalize every candidate in a trace, BEFORE fusion.

    Order matters: RRF keys on (video_id, frame_id), so a video indexed under
    both `L26_V416` and `L26e_V416` only merges into one fused entry if the
    ids are cleaned first. Normalizing after fusion instead leaves two
    half-weighted entries for the same frame and measurably reorders voting
    (regressed p1-18 off its ground-truth video, 27/8).
    """
    updates: dict[str, list[Candidate]] = {}
    for field in type(trace).model_fields:
        pool = getattr(trace, field, None)
        if not isinstance(pool, list) or not pool:
            continue
        if not isinstance(pool[0], Candidate):
            continue
        updates[field] = [
            cand
            if (clean := normalize_video_id(cand.video_id)) == cand.video_id
            else cand.model_copy(update={"video_id": clean})
            for cand in pool
        ]
    return trace.model_copy(update=updates) if updates else trace
