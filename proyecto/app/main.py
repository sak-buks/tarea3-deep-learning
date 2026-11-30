"""API de inferencia (FastAPI): /health, /ready, /model_info, /predict_text, /predict_image.

Ejecutar:  uvicorn app.main:app --port 8000   (desde proyecto/, con MODELS_DIR apuntando a los artefactos)
Los modelos se cargan una vez al iniciar; si un artefacto falta, /ready responde 503 y el endpoint correspondiente también.
"""
from __future__ import annotations
import io, logging, time, uuid
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format='{"t":"%(asctime)s","nivel":"%(levelname)s","msg":"%(message)s"}')
log = logging.getLogger("api")
MAX_PIXELES = 2048 * 2048


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=50_000)


class TextOut(BaseModel):
    label: str
    probabilities: dict[str, float]
    model_version: str
    request_id: str
    latency_ms: float


class ImageOut(BaseModel):
    n_instancias: int
    rles: list[str]
    alto: int
    ancho: int
    model_version: str
    request_id: str
    latency_ms: float


def cargar_modelos(app: FastAPI) -> None:
    from app.modelos import ModeloImagen, ModeloTexto
    for nombre, cls in (("texto", ModeloTexto), ("imagen", ModeloImagen)):
        try:
            setattr(app.state, nombre, cls())
        except Exception as e:  # artefacto ausente o dependencia no instalada
            log.warning(f"modelo {nombre} no disponible: {e}"); setattr(app.state, nombre, None)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not getattr(app.state, "texto", None) and not getattr(app.state, "imagen", None):
        cargar_modelos(app)
    yield


app = FastAPI(title="Tarea 3: API de inferencia", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    estado = {k: getattr(app.state, k, None) is not None for k in ("texto", "imagen")}
    if not all(estado.values()):
        raise HTTPException(503, detail=estado)
    return {"status": "ready", **estado}


@app.get("/model_info")
def model_info():
    out = {}
    for k in ("texto", "imagen"):
        m = getattr(app.state, k, None)
        out[k] = None if m is None else {"version": m.version, "hash_artefacto": m.hash, **m.meta.get("info", {})}
    return out


@app.post("/predict_text", response_model=TextOut)
def predict_text(payload: TextIn):
    m = getattr(app.state, "texto", None)
    if m is None:
        raise HTTPException(503, "modelo de texto no disponible")
    t0, rid = time.perf_counter(), str(uuid.uuid4())
    probs = m.predict_proba(payload.text); label = max(probs, key=probs.get)
    ms = (time.perf_counter() - t0) * 1e3
    log.info(f"predict_text request_id={rid} label={label} latency_ms={ms:.1f}")
    return TextOut(label=label, probabilities=probs, model_version=m.version, request_id=rid, latency_ms=ms)


@app.post("/predict_image", response_model=ImageOut)
async def predict_image(file: UploadFile = File(...)):
    from PIL import Image
    from tarea3.rle import label_map_to_rles
    m = getattr(app.state, "imagen", None)
    if m is None:
        raise HTTPException(503, "modelo de imagen no disponible")
    try:
        img = np.asarray(Image.open(io.BytesIO(await file.read())).convert("L"))
    except Exception:
        raise HTTPException(422, "el archivo no es una imagen válida")
    if img.size > MAX_PIXELES:
        raise HTTPException(413, "imagen demasiado grande")
    t0, rid = time.perf_counter(), str(uuid.uuid4())
    lbl = m.segment(img); rles = label_map_to_rles(lbl)
    ms = (time.perf_counter() - t0) * 1e3
    log.info(f"predict_image request_id={rid} n={len(rles)} latency_ms={ms:.1f}")
    return ImageOut(n_instancias=len(rles), rles=rles, alto=img.shape[0], ancho=img.shape[1], model_version=m.version,
                    request_id=rid, latency_ms=ms)
