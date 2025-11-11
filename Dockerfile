FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# install system dependencies + ffmpeg
RUN apt-get update && apt-get install -y \
    build-essential cmake libffi-dev libsndfile1 \
    libavcodec-dev libavformat-dev libavdevice-dev \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*


# install python dependencies
COPY ./requirements.txt /app
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

RUN rm -rf /root/.cache/whisper && \
    python -c "import whisper; whisper.load_model('base')"

# copy project
COPY . /app

EXPOSE 8000

RUN chmod +x start.sh start-dev.sh

CMD ["./start.sh"]
