FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-ctranslate2-docker.txt .
RUN pip install --no-cache-dir --retries 8 --timeout 60 --require-hashes --no-deps --only-binary=:all: -r requirements-ctranslate2-docker.txt
RUN pip install --no-cache-dir --retries 8 --timeout 60 -r requirements.txt
RUN python -m nltk.downloader -d /usr/local/share/nltk_data punkt_tab
COPY . .
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
