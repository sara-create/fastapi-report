import os
import tempfile
import torchaudio
from fastapi import UploadFile, File, APIRouter
from nemo.collections.asr.models import ClusteringDiarizer
from nemo.utils import logging

router = APIRouter()

# Désactiver les logs verbeux
logging.disable(logging.INFO)


@router.post("/diarize-nemo")
async def diarize_audio(file: UploadFile = File(...)):
    """
    Upload un fichier audio et renvoie les segments avec les IDs des locuteurs.
    """

    # Sauvegarde temporaire
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
        audio_path = tmp_audio.name
        contents = await file.read()
        tmp_audio.write(contents)

    # Convertir en 16kHz mono
    waveform, sr = torchaudio.load(audio_path)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    torchaudio.save(audio_path, waveform, 16000)

    # Pipeline NeMo
    diarizer = ClusteringDiarizer(
        cfg={
            "paths": {"audio_file": audio_path},
            "diarizer": {
                "oracle_vad": False,
                "vad_model": "vad_multilingual_marblenet",
                "speaker_embeddings": {
                    "model_path": "titanet_large",
                },
                "clustering": {
                    "max_num_speakers": 10,
                },
            },
        }
    )

    print("⏳ Détection des locuteurs en cours...")
    diarizer.diarize()

    # Résultats
    output_dir = diarizer.export_dir
    rttm_path = os.path.join(
        output_dir, "pred_rttms", os.path.basename(audio_path).replace(".wav", ".rttm")
    )

    # Parser le fichier RTTM
    segments = []
    if os.path.exists(rttm_path):
        with open(rttm_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 8:
                    speaker = parts[7]
                    start = float(parts[3])
                    duration = float(parts[4])
                    end = start + duration
                    segments.append({"speaker": speaker, "start": start, "end": end})

    # Nettoyage
    os.remove(audio_path)

    return {
        "segments": segments,
        "num_speakers": len(set(s["speaker"] for s in segments)),
    }
