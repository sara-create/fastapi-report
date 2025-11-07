
from fastapi import APIRouter, UploadFile, File, status
from pydantic import BaseModel
from typing import Dict
import tempfile
import whisper  

router = APIRouter()


model = whisper.load_model("base")


class TranscriptionOutput(BaseModel):
    text: str


@router.post(
    "/transcribe",
    status_code=status.HTTP_200_OK,
    response_model=TranscriptionOutput
)
async def transcribe_audio(file: UploadFile = File(...)) -> Dict:
    
    # Endpoint pour convertir un fichier audio en texte.
    # Sauvegarder le fichier audio temporairement
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    # Transcrire l'audio
    print("The path is:", tmp_path)
    result = model.transcribe(tmp_path)
    text = result["text"]

    return {"text": text}


"""

from fastapi import FastAPI, APIRouter, UploadFile, File, status
from pydantic import BaseModel
from typing import Dict
import openai
import os
from io import BytesIO


# Charger la clé OpenAI depuis la variable d'environnement
openai.api_key = os.getenv("OPENAI_API_KEY")

router = APIRouter()


# ---------------- Transcription Audio ----------------
class TranscriptionOutput(BaseModel):
    text: str

@router.post(
    "/transcribe",
    status_code=status.HTTP_200_OK,
    response_model=TranscriptionOutput
)
async def transcribe_audio(file: UploadFile = File(...)) -> Dict:
    # Endpoint pour convertir un fichier audio en texte via OpenAI API.
    # Lire le fichier audio en bytes
    audio_bytes = await file.read()
    audio_file = BytesIO(audio_bytes)
    try:
        # Appel à l'API OpenAI Whisper
        transcript = openai.Audio.transcribe(
            file=audio_file,
            model="whisper-1",
            response_format="text"
        )
        return {"text": transcript["text"]}
    except Exception as e:
        # Gestion des erreurs
        return {"text": "", "error": str(e)}

"""
