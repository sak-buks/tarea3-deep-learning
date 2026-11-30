# Imagen de inferencia multi-etapa (CPU), usuario no root, sin datos de entrenamiento.
FROM python:3.11-slim AS builder
WORKDIR /w
COPY requirements-api.lock .
RUN pip install --no-cache-dir --prefix=/install -r requirements-api.lock

FROM python:3.11-slim
RUN useradd -m appuser
COPY --from=builder /install /usr/local
WORKDIR /srv
COPY src/ src/
COPY app/ app/
COPY models/ models/
ENV PYTHONPATH=/srv/src:/srv MODELS_DIR=/srv/models PYTHONUNBUFFERED=1
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
