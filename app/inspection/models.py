from pydantic import BaseModel, Field

class InspectionFrame(BaseModel):
    folder_id: str
    video_id: str
    frame_id: int
    match_count: int = 1
    priority_score: float = 1.0
    sources: list[str] = Field(default_factory=list)
    rank: int = 0
    selection_order: int | None = None

def frame_key(frame: InspectionFrame | dict) -> tuple[str, str, int]:
    if isinstance(frame, dict):
        return (frame["folder_id"], frame["video_id"], int(frame["frame_id"]))
    return (frame.folder_id, frame.video_id, frame.frame_id)
