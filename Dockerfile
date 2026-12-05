FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY claimback ./claimback
RUN pip install .

COPY samples ./samples
RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "claimback.api:app", "--host", "0.0.0.0", "--port", "8000"]
