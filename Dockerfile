FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EMBEDDING_BACKEND=onnx \
    HF_HOME=/home/appuser/.cache/huggingface \
    DOCULENS_CACHE=/home/appuser/.cache/vector-index \
    OMP_NUM_THREADS=2

WORKDIR /app

RUN groupadd --system appuser && \
    useradd --system --create-home --gid appuser appuser

COPY requirements.txt .
RUN python -m pip install -r requirements.txt

COPY --chown=appuser:appuser . .

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
