# Serving image: FastAPI scorer, CPU-only (Free Tier t3.micro / local compose).
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first for layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir \
    pandas numpy scikit-learn lightgbm mlflow fastapi "uvicorn[standard]" \
    pydantic pydantic-settings sqlalchemy psycopg2-binary pyarrow

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .

# Non-root runtime user.
RUN useradd -m appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status==200 else 1)"

CMD ["uvicorn", "creditrisk.serve:app", "--host", "0.0.0.0", "--port", "8000"]
