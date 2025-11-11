import ollama
from fastapi import APIRouter, UploadFile, File, Form
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from reportlab.lib import colors
from fastapi.responses import StreamingResponse


router = APIRouter()


@router.post("/summary_ollama")
async def summary_ollama(
    transcription: str = Form(None), file: UploadFile = File(None)
):
    """
    Génère un compte-rendu de réunion à partir d'une transcription ou d'un fichier texte,
    en utilisant Ollama, et renvoie un PDF.
    """
    if file:
        text = (await file.read()).decode("utf-8")
    elif transcription:
        text = transcription
    else:
        return {"error": "Veuillez fournir une transcription ou un fichier."}

    text = text[:20000]  # limite de sécurité

    meeting_minutes = generate_meeting_minutes(text)
    pdf_bytes = create_meeting_pdf(meeting_minutes)

    return StreamingResponse(
        BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=compte_rendu.pdf"},
    )


def generate_meeting_minutes(transcription: str) -> str:
    """
    Utilise Ollama pour générer un compte rendu clair, synthétique et actionnable
    à partir d'une transcription.
    """
    import ollama
    import re

    # Nettoyage initial du texte (optionnel)
    transcription = transcription.strip()[:20000]  # limite de sécurité

    # Nouveau prompt amélioré
    system_message = """Tu es un assistant expert en rédaction de comptes rendus professionnels.
    Ton style doit être clair, synthétique et fluide.
    Rédige uniquement les sections demandées, pas de répétitions ni de phrases narratives inutiles.
    """

    user_prompt = f"""
    À partir de la transcription suivante, rédige un **compte rendu de réunion professionnel**.
    Le compte rendu doit contenir uniquement ces trois sections :

    1. **Résumé de la réunion** : 2 à 3 phrases synthétiques maximum par sujet, pas de répétitions.
    2. **Thématiques clés** : liste claire et distincte des sujets abordés.
    3. **Actions à mener** : format "Responsable : action concrète", phrases courtes et actionnables.

    Contraintes :
    - Pas de phrases narratives, commentaires ou jugements.
    - Ne pas inventer d'informations.
    - Rédige de manière fluide et professionnelle.
    - Utilise un style rédigé, pas uniquement des puces.

    Transcription :
    {transcription}
    """

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt},
    ]

    MODEL = "llama3.2:1b"
    response = ollama.chat(model=MODEL, messages=messages)
    result = response["message"]["content"]

    # Nettoyage final du texte
    cleaned = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL).strip()
    return cleaned


def create_meeting_pdf(meeting_text: str) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
    from reportlab.lib import colors
    from io import BytesIO

    # Nettoyage du texte
    meeting_text = meeting_text.strip()
    meeting_text = re.sub(r"\*\*", "", meeting_text)  # supprimer les **
    meeting_text = re.sub(
        r"\s*-\s+", "\n\n• ", meeting_text
    )  # transformer les tirets en puces
    meeting_text = re.sub(
        r"(Thématiques Clés|Actions À Mener)", r"\n\1\n", meeting_text
    )  # séparer les titres
    meeting_text = re.sub(
        r"\n{2,}", "\n\n", meeting_text
    )  # limiter les sauts de ligne multiples

    # Création du PDF
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=60,
        bottomMargin=50,
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=colors.HexColor("#1F4E79"),
        alignment=1,
        spaceAfter=20,
    )

    section_style = ParagraphStyle(
        "SectionStyle",
        parent=styles["Heading2"],
        fontSize=14,
        textColor=colors.HexColor("#0B5394"),
        backColor=colors.HexColor("#E8F0FE"),
        spaceBefore=12,
        spaceAfter=8,
        leftIndent=5,
        rightIndent=5,
        leading=16,
    )

    text_style = ParagraphStyle(
        "TextStyle",
        parent=styles["Normal"],
        fontSize=11,
        leading=16,
        alignment=4,
        spaceAfter=12,
    )

    elements = []
    elements.append(Paragraph("Compte-rendu de réunion", title_style))
    elements.append(
        HRFlowable(width="100%", color=colors.HexColor("#1F4E79"), thickness=1)
    )
    elements.append(Spacer(1, 15))

    # Découper par sections simples
    lines = meeting_text.split("\n")
    for line in lines:
        line_strip = line.strip()
        if line_strip.lower() in ["thématiques clés", "actions à mener"]:
            elements.append(Paragraph(line_strip, section_style))
            elements.append(Spacer(1, 6))
            elements.append(
                HRFlowable(
                    width="100%", color=colors.HexColor("#B0C4DE"), thickness=0.5
                )
            )
            elements.append(Spacer(1, 6))
        elif line_strip:
            elements.append(Paragraph(line_strip, text_style))
            elements.append(Spacer(1, 4))

    # Générer le PDF
    doc.build(elements)
    pdf = buffer.getvalue()
    buffer.close()
    return pdf
