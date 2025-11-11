import openai
from fastapi import APIRouter, Form, status
from pydantic import BaseModel


router = APIRouter()


class SummaryOutput(BaseModel):
    meeting_minutes: str


def generate_structured_summary(transcription: str) -> str:
    prompt = f"""
    Tu es un assistant expert pour générer des comptes-rendus de réunions.
    À partir de cette transcription, crée un résumé structuré avec :
    1. Résumé global
    2. Thématiques principales
    3. Actions à suivre / tâches
    Transcription :
    {transcription}

    Guidelines :
    - Sois concis et précis
    - Priorise les informations actionnables
    - Utilise un format clair (Markdown ou JSON)
    - Si l'information est manquante ou vague, note-le explicitement
    """

    response = openai.chat.completions.create(
        model="gpt-3.5-turbo",  # ou gpt-3.5-turbo
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )

    # La réponse est maintenant dans response.choices[0].message.content
    summary = response.choices[0].message.content
    return summary


@router.post(
    "/summarize_meeting", status_code=status.HTTP_200_OK, response_model=SummaryOutput
)
async def summarize_meeting(transcription: str = Form(...)):
    summary = generate_structured_summary(transcription)
    return {"meeting_minutes": summary}
