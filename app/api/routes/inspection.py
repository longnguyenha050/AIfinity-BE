from typing import List

from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from pydantic import BaseModel

from app.inspection.models import InspectionFrame
from app.inspection.parser import parse_csv_content, CSVParseException
from app.inspection.service import merge_sources

router = APIRouter(tags=["inspection"])

class InspectionMergeResponse(BaseModel):
    results: List[InspectionFrame]
    source_count: int
    total_unique_frames: int

@router.post("/merge", response_model=InspectionMergeResponse)
async def merge_inspection_sources(
    files: List[UploadFile] = File(...),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
        
    parsed_sources = []
    
    for file in files:
        content = await file.read()
        try:
            decoded_content = content.decode("utf-8-sig") # handle BOM if present
        except UnicodeDecodeError:
            decoded_content = content.decode("latin-1")
            
        source_name = file.filename or "Unknown"
        try:
            parsed_frames = parse_csv_content(decoded_content, source_name)
            parsed_sources.append(parsed_frames)
        except CSVParseException as e:
            raise HTTPException(status_code=400, detail=str(e))
            
    merged_results = merge_sources(parsed_sources)
    
    return InspectionMergeResponse(
        results=merged_results,
        source_count=len(parsed_sources),
        total_unique_frames=len(merged_results)
    )

@router.post("/parse", response_model=InspectionMergeResponse)
async def parse_inspection_source(
    file: UploadFile = File(...)
):
    content = await file.read()
    try:
        decoded_content = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded_content = content.decode("latin-1")
        
    source_name = file.filename or "Unknown"
    try:
        parsed_frames = parse_csv_content(decoded_content, source_name)
    except CSVParseException as e:
        raise HTTPException(status_code=400, detail=str(e))
        
    # Standardize output by running through merge logic (even though it's 1 source)
    merged_results = merge_sources([parsed_frames])
    
    return InspectionMergeResponse(
        results=merged_results,
        source_count=1,
        total_unique_frames=len(merged_results)
    )
