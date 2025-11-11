from fastapi import APIRouter, UploadFile, File, status, Response
import tempfile
import whisper
from faster_whisper import WhisperModel
from io import BytesIO
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from datetime import datetime
import textwrap
import whisperx
from fastapi.responses import FileResponse
import torch
import gc
from whisperx.diarize import DiarizationPipeline
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from dotenv import load_dotenv
import os


router = APIRouter()

model = whisper.load_model("base")

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN is None:
    raise ValueError("HF_TOKEN n'est pas défini !")


@router.post("/transcribe", status_code=status.HTTP_200_OK, response_class=Response)
async def transcribe_audio(file: UploadFile = File(...)):
    """
    Outil pour convertir un fichier audio en texte (en utilisant Whisper),
    puis retourner la transcription au format PDF.
    """
    # Sauvegarde temporaire du fichier audio
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    # Transcription Whisper
    result = model.transcribe(tmp_path)
    text = result["text"]

    # Génération du PDF
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    # Titre
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, height - 50, "Audio Transcription")

    # Date
    pdf.setFont("Helvetica", 10)
    pdf.drawString(
        50, height - 70, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    # Préparation du texte
    pdf.setFont("Helvetica", 12)
    left_margin = 50
    right_margin = 50
    usable_width = width - left_margin - right_margin
    y = height - 100
    line_height = 18
    y_min = 50

    # Découpage du texte en lignes
    wrapped_text = textwrap.wrap(text, width=90)

    for i, line in enumerate(wrapped_text):
        if y < y_min:
            pdf.showPage()
            pdf.setFont("Helvetica", 12)
            y = height - 50

        words = line.split()
        if len(words) == 1 or i == len(wrapped_text) - 1:
            # Dernière ligne ou ligne avec un seul mot , alignée à gauche
            pdf.drawString(left_margin, y, line)
        else:
            # Justification
            total_words_width = sum(pdf.stringWidth(w, "Helvetica", 12) for w in words)
            space_count = len(words) - 1
            extra_space = (usable_width - total_words_width) / space_count

            x = left_margin
            for w in words:
                pdf.drawString(x, y, w)
                x += pdf.stringWidth(w, "Helvetica", 12) + extra_space

        y -= line_height

    pdf.save()
    buffer.seek(0)

    # Retourner le PDF
    return Response(
        content=buffer.read(),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=transcription.pdf"},
    )


# using Fast-whisper

model_size = "base"
fast_model = WhisperModel(model_size, device="cpu", compute_type="int8")


@router.post(
    "/transcribe_fast_whisper",
    status_code=status.HTTP_200_OK,
    response_class=Response,  # On renvoie un PDF
)
async def transcribe_audio_fast(file: UploadFile = File(...)):
    """
    Endpoint pour convertir un fichier audio en texte avec Faster-Whisper,
    puis générer un PDF justifié et paginé.
    """
    # Sauvegarder temporairement l'audio
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    # Transcrire l'audio
    segments, info = fast_model.transcribe(tmp_path, beam_size=5)
    print(
        "Detected language '%s' with probability %f"
        % (info.language, info.language_probability)
    )

    # --- Génération PDF ---
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    # Titre et date
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, height - 50, "Transcription Audio")
    pdf.setFont("Helvetica", 10)
    pdf.drawString(
        50, height - 70, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    # Paramètres texte
    pdf.setFont("Helvetica", 12)
    left_margin = 50
    right_margin = 50
    usable_width = width - left_margin - right_margin
    y = height - 100
    line_height = 18
    y_min = 50

    # Parcourir les segments
    for segment in segments:
        header = f"[{segment.start:.2f}s -> {segment.end:.2f}s]:"
        if y < y_min:
            pdf.showPage()
            pdf.setFont("Helvetica", 12)
            y = height - 50
        pdf.setFont("Helvetica-Bold", 12)
        pdf.drawString(left_margin, y, header)
        y -= line_height

        # Justifier le texte
        pdf.setFont("Helvetica", 12)
        wrapped_text = textwrap.wrap(segment.text, width=90)
        for line in wrapped_text:
            if y < y_min:
                pdf.showPage()
                pdf.setFont("Helvetica", 12)
                y = height - 50

            words = line.split()
            if len(words) == 1 or line == wrapped_text[-1]:
                pdf.drawString(left_margin, y, line)
            else:
                total_words_width = sum(
                    pdf.stringWidth(w, "Helvetica", 12) for w in words
                )
                space_count = len(words) - 1
                extra_space = (usable_width - total_words_width) / space_count
                x = left_margin
                for w in words:
                    pdf.drawString(x, y, w)
                    x += pdf.stringWidth(w, "Helvetica", 12) + extra_space
            y -= line_height

        y -= line_height // 2  # petit espace entre segments

    pdf.save()
    buffer.seek(0)

    # Retourner le PDF
    return Response(
        content=buffer.read(),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=transcription.pdf"},
    )


# using pyannote-whisper

device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"
BATCH_SIZE = 16


@router.post(
    "/transcribe_diarize",
    status_code=status.HTTP_200_OK,
)
async def transcribe_and_diarize(file: UploadFile = File(...)) -> FileResponse:
    """
    Transcrit un fichier audio avec WhisperX + diarization + export PDF
    """
    # ==============================
    # 1. Sauvegarde du fichier audio
    # ==============================
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    # ==============================
    # 2. Chargement et transcription WhisperX
    # ==============================
    print(" Loading WhisperX model...")
    model = whisperx.load_model("base", device, compute_type=compute_type)

    audio = whisperx.load_audio(tmp_path)
    result = model.transcribe(audio, batch_size=BATCH_SIZE)
    print("Transcription done")

    # Libération mémoire GPU si nécessaire
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    del model

    # ==============================
    # 3. Alignement temporel précis
    # ==============================
    print("Alignement temporel...")
    model_a, metadata = whisperx.load_align_model(
        language_code=result["language"], device=device
    )
    result = whisperx.align(result["segments"], model_a, metadata, audio, device)
    print("Alignement terminé.")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    del model_a

    # ==============================
    # 4. Diarization (séparation des locuteurs)
    # ==============================
    print("Détection des locuteurs...")

    diarize_model = DiarizationPipeline(use_auth_token=HF_TOKEN, device=device)
    diarize_segments = diarize_model(audio)
    print("Diarization terminée.")

    # Fusion transcription + locuteurs
    result = whisperx.assign_word_speakers(diarize_segments, result)

    # ==============================
    # 5. Génération du PDF
    # ==============================
    print("Génération du PDF...")
    pdf_path = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf").name
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    styles = getSampleStyleSheet()
    justified = ParagraphStyle("Justified", parent=styles["Normal"], alignment=4)
    story = []

    for seg in result["segments"]:
        speaker = seg.get("speaker", "Unknown")
        text = f"<b>{speaker}:</b> {seg['text']}"
        story.append(Paragraph(text, justified))
        story.append(Spacer(1, 8))

    doc.build(story)
    print("PDF généré :", pdf_path)

    return FileResponse(
        pdf_path, media_type="application/pdf", filename="transcription_diarized.pdf"
    )
