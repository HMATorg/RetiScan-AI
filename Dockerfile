FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Minimal runtime libs for OpenCV headless and Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-portable.txt ./
RUN pip install --upgrade pip && pip install -r requirements-portable.txt

COPY app.py pyproject.toml train_config.json ./
COPY .streamlit/ ./.streamlit/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY deploy/ ./deploy/
COPY models/ ./models/
COPY results/ ./results/

RUN useradd --create-home --shell /bin/bash retiscan && chown -R retiscan:retiscan /app
USER retiscan

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
