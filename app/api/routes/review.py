from fastapi import APIRouter

router = APIRouter()


@router.post("/review")
async def submit_review():
    return {"status": "reviewed"}
