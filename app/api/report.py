from fastapi import APIRouter, UploadFile, File
from app.services.report_service import process_audio

router = APIRouter()

@router.post("/report/")
async def generate_report(audio_file: UploadFile = File(...)):
    return await process_audio(audio_file)
