# Audio Analysis API (FastAPI + Whisper + Ollama)

Une API FastAPI permettant d’analyser des fichiers audio :
- **Transcription automatique** (via OpenAI Whisper)
- **Diarization** (séparation des locuteurs)
- **Analyse textuelle** (via un modèle local Ollama)

---

## Fonctionnalités principales

- **Transcription audio** avec Whisper (`base` ou autre modèle)
- **Diarization** (détection des différents locuteurs)
- **Analyse de texte** via un LLM local (Ollama)
- **API prête pour la production** avec FastAPI et Docker
- **Support CPU / GPU** selon la configuration

---

## Structure du projet

```
.
├── app/
│   ├── api/             # Routes principales
│   ├── services/        # Traitement audio et texte
│   ├── utils/           # Fonctions utilitaires
│   └── __init__.py
├── main.py              # Point d’entrée FastAPI
├── requirements.txt     # Dépendances Python
├── Dockerfile           # Configuration Docker
├── .env                 # Variables d’environnement (non commité)
├── start.sh             # Script de lancement
└── README.md
```

---

## ⚙️ Prérequis

- **Python 3.11+**
- **Docker** (optionnel)
- **[Ollama](https://ollama.com/download)** installé localement (pour la partie LLM)

> 💡 Vérifie que Ollama fonctionne avec `ollama run llama3` avant de lancer l’API.

---

## 🧩 Installation

### 🐍 En local (sans Docker)

1. Clone le projet :
   ```bash
   git clone <repo-url>
   cd audio-analysis-api
   ```

2. Crée un environnement virtuel :
   ```bash
   python -m venv venv
   source venv/bin/activate  # Sur Windows: venv\Scripts\activate
   ```

3. Installe les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

4. Crée un fichier `.env` à la racine :
   ```
   HF_TOKEN=ton_token_huggingface
   OLLAMA_HOST=http://localhost:11434
   DEVICE=cpu
   ```

5. Installe **ffmpeg** (obligatoire pour Whisper) :
   - macOS : `brew install ffmpeg`
   - Ubuntu/Debian : `sudo apt install ffmpeg`
   - Windows : via [ffmpeg.org](https://ffmpeg.org/download.html)

6. Lance l’application :
   ```bash
   uvicorn main:app --reload
   ```

7. Accède à l’API :
   - Swagger UI → [http://localhost:8000/docs](http://localhost:8000/docs)
   - ReDoc → [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

### 🐳 Avec Docker (recommandé)

1. Vérifie qu’**Ollama tourne localement** :
   ```bash
   ollama serve
   ```
   et qu’il est accessible via [http://localhost:11434](http://localhost:11434)

2. Build et lance le conteneur :
   ```bash
   docker build -t audio-api .
   docker run -p 8000:8000 --env-file .env audio-api
   ```

3. L’API sera disponible sur [http://localhost:8000](http://localhost:8000)

---

## 🧠 Variables d’environnement

| Variable | Description | Obligatoire |
|-----------|--------------|--------------|
| `HF_TOKEN` | Token Hugging Face (pour Whisper) | ✅ |
| `OLLAMA_HOST` | Hôte local de Ollama | ✅ |
| `DEVICE` | Périphérique d’exécution (`cpu` ou `cuda`) | optionnel |

---

## 🧪 Exemple d’appel API

**POST /analyze**

```bash
curl -X POST "http://localhost:8000/analyze"   -F "file=@sample.wav"
```




---

## 📦 Dockerfile (résumé)

Le conteneur inclut :
- Python 3.11
- ffmpeg
- Installation via `requirements.txt`
- Copie du projet et exécution via `start.sh`

---
