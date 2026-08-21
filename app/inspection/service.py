from typing import List

from app.inspection.models import InspectionFrame, frame_key

def merge_sources(parsed_sources: List[List[dict]]) -> List[InspectionFrame]:
    """
    Merges frames from multiple sources.
    - Each source contributes uniquely per frame.
    - Calculates match_count.
    - Calculates priority_score = match_count.
    - Sorts by priority_score DESC.
    """
    frame_map: dict[tuple[str, str, int], InspectionFrame] = {}
    
    for source_frames in parsed_sources:
        for frame_dict in source_frames:
            key = frame_key(frame_dict)
            source_name = frame_dict.get("source", "Unknown")
            
            if key not in frame_map:
                frame_map[key] = InspectionFrame(
                    folder_id=frame_dict["folder_id"],
                    video_id=frame_dict["video_id"],
                    frame_id=frame_dict["frame_id"],
                    match_count=1,
                    priority_score=1.0,
                    sources=[source_name]
                )
            else:
                existing_frame = frame_map[key]
                if source_name not in existing_frame.sources:
                    existing_frame.match_count += 1
                    existing_frame.priority_score = float(existing_frame.match_count)
                    existing_frame.sources.append(source_name)
                    
    # Sort by priority_score DESC, then match_count DESC, then folder/video/frame for determinism
    sorted_frames = sorted(
        frame_map.values(),
        key=lambda x: (x.priority_score, x.match_count, x.folder_id, x.video_id, -x.frame_id),
        reverse=True
    )
    
    # Assign ranks
    for rank, frame in enumerate(sorted_frames, start=1):
        frame.rank = rank
        
    return sorted_frames
