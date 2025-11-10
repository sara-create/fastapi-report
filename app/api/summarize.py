from fastapi import APIRouter, UploadFile, File, Form
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
import torch

router = APIRouter()

# Charger le modèle MBART multilingue
model_name = "facebook/mbart-large-50-many-to-many-mmt"
tokenizer = MBart50TokenizerFast.from_pretrained(model_name)
model = MBartForConditionalGeneration.from_pretrained(model_name)

# Définir la langue (tu peux adapter dynamiquement selon la transcription)
tokenizer.src_lang = "fr_XX"  # ou "en_XX" selon ton besoin

@router.post("/summarize")
async def summarize(transcription: str = Form(None), file: UploadFile = File(None)):
    """Résumé structuré à partir d'une transcription ou d'un fichier texte."""
    if file:
        text = (await file.read()).decode("utf-8")
    elif transcription:
        text = transcription
    else:
        return {"error": "Veuillez fournir une transcription ou un fichier."}

    # Tronquer si le texte est trop long (MBART limite à ~1024 tokens)
    text = text[:4000]

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    summary_ids = model.generate(
        **inputs,
        num_beams=4,
        length_penalty=2.0,
        max_length=200,
        min_length=50,
        no_repeat_ngram_size=3,
    )
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    # Structurer le résumé
    structured_summary = {
        "Résumé global": summary,
        "Thématiques": extract_topics(summary),
        "Actions": extract_actions(summary),
    }

    return structured_summary


def extract_topics(summary: str):
    """Extraction très simple de thématiques (à améliorer plus tard)."""
    import re
    sentences = re.split(r'[.!?]', summary)
    keywords = [s.strip() for s in sentences if len(s.split()) > 3]
    return keywords[:5]


def extract_actions(summary: str):
    """Détecte des verbes d’action simples."""
    action_words = ["faire", "prévoir", "organiser", "contacter", "vérifier", "corriger"]
    actions = [sent for sent in summary.split(".") if any(w in sent.lower() for w in action_words)]
    return actions[:5]
