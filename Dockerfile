# CardioLLM API image: FastAPI + LangGraph + the ECG model, the risk model and the RAG index.
# The LLM is not inside: it runs in the Ollama container (docker-compose.yml) or on Groq.
#
#   docker build -t <dockerhub-user>/cardiollm-api .
#
# No secret is baked in: the .env file (Groq key) is passed when the container starts.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    NLTK_DATA=/opt/nltk_data \
    PYTHONPATH=/app/src

WORKDIR /app

# 1. CPU-only PyTorch: about 200 MB instead of several GB of GPU libraries we do not use.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. The other dependencies, read from pyproject.toml (this layer is reused while they do not change).
#    The code is run from /app/src and not installed as a package, because config.py resolves
#    models/ and data/ relative to the project folder.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" > /tmp/requirements.txt \
 && pip install -r /tmp/requirements.txt

# 3. Code, knowledge base and trained models (13 MB ECG model, 2 MB risk model, demo ECGs).
COPY src ./src
COPY data/knowledge_base ./data/knowledge_base
COPY models ./models

# 4. Build the RAG index now, so the image works offline. This also downloads bge-small
#    (Hugging Face) and the NLTK word lists into the image.
RUN python -m cardiollm.rag.indexer \
 && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Defaults for a container; docker-compose.yml and .env can override them.
ENV API_HOST=0.0.0.0 \
    API_PORT=8000 \
    CHAT_DB_PATH=/data/conversations.sqlite \
    LLM_BASE_URL=http://ollama:11434/v1 \
    LLM_MODEL=qwen3.5:4b \
    LLM_REASONING_EFFORT=none \
    LLM_MAX_TOKENS=500 \
    LLM_TIMEOUT_S=900 \
    RAG_TOP_K=3 \
    RAG_MAX_CHUNKS_PER_DOC=1 \
    HISTORY_MESSAGES=6 \
    HF_HUB_OFFLINE=1

# Run as a normal user; saved conversations go to /data (a Docker volume).
RUN useradd --create-home --uid 1000 cardio \
 && mkdir -p /data \
 && chown -R cardio /data /app/models /opt/hf
USER cardio

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["python", "-m", "cardiollm.api"]
