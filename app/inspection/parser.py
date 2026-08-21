import csv
from io import StringIO
from typing import Iterator

from app.core.exceptions import AICBaseException

class CSVParseException(AICBaseException):
    pass

def parse_csv_content(content: str, source_name: str) -> list[dict]:
    """
    Parses a CSV string and normalizes it into a list of dictionaries with 
    folder_id, video_id, and frame_id. Deduplicates within the same source.
    """
    lines = content.strip().splitlines()
    if not lines:
        return []

    # Check if there is a header
    first_line = lines[0].lower()
    has_header = "video_id" in first_line or "frame_id" in first_line

    reader = csv.reader(lines[1:] if has_header else lines)
    
    unique_frames = {}
    
    for row_idx, row in enumerate(reader, start=2 if has_header else 1):
        if not row:
            continue
            
        row = [col.strip() for col in row if col.strip()]
        if not row:
            continue
            
        folder_id = None
        video_id = None
        frame_id = None

        try:
            if has_header:
                headers = [h.strip().lower() for h in lines[0].split(',')]
                row_dict = dict(zip(headers, row))
                
                if "folder_id" in row_dict and "video_id" in row_dict and "frame_id" in row_dict:
                    folder_id = row_dict["folder_id"]
                    video_id = row_dict["video_id"]
                    frame_id = int(row_dict["frame_id"])
                elif "video_id" in row_dict and "frame_id" in row_dict:
                    video_id = row_dict["video_id"]
                    frame_id = int(row_dict["frame_id"])
                    # Extract folder_id from video_id, e.g., L00_V000
                    parts = video_id.split('_')
                    if len(parts) >= 2:
                        folder_id = parts[0]
                    else:
                        folder_id = "UNKNOWN"
            else:
                # Format: L00_V000, 1234
                if len(row) >= 2:
                    video_id = row[0]
                    frame_id = int(row[1])
                    parts = video_id.split('_')
                    if len(parts) >= 2:
                        folder_id = parts[0]
                    else:
                        folder_id = "UNKNOWN"
                else:
                    raise ValueError("Row does not have enough columns")
                    
            if not folder_id or not video_id or frame_id is None:
                 raise ValueError("Could not parse required fields")
                 
            key = (folder_id, video_id, frame_id)
            if key not in unique_frames:
                unique_frames[key] = {
                    "folder_id": folder_id,
                    "video_id": video_id,
                    "frame_id": frame_id,
                    "source": source_name
                }
        except Exception as e:
            raise CSVParseException(f"Error parsing row {row_idx} in source '{source_name}': {e}")
            
    return list(unique_frames.values())
