FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag_platform ./rag_platform
COPY data ./data

RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://localhost:{os.getenv(\"PORT\",\"8000\")}/health')" || exit 1

# Render injects $PORT; default to 8000 locally. Bind 0.0.0.0 so the platform can route traffic.
CMD ["sh", "-c", "uvicorn rag_platform.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
