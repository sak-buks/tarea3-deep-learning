"""Carga de los modelos servidos por la API.

- Texto: TF-IDF + regresión logística (mejor modelo que corre en CPU sin GPU; DistilBERT queda fuera del contenedor por
  costo y porque sus pesos no se versionan). Artefacto: models/texto_lr.joblib + texto_lr.json (exportar_modelos.py).
- Imagen: Cellpose cyto2 fine-tuned (mejor modelo de segmentación, AP test 0.283), semilla 0, con el post-proceso
  elegido en validación. Artefacto: models/cellpose_cyto2_ft_s0 + cellpose.json.
Los modelos se cargan una vez (lifespan) y exponen versión y hash del artefacto en /model_info.
"""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
import numpy as np

MODELS_DIR = Path(os.environ.get("MODELS_DIR", Path(__file__).resolve().parents[1] / "models"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


class ModeloTexto:
    def __init__(self, d: Path = MODELS_DIR):
        import joblib
        self.meta = json.loads((d / "texto_lr.json").read_text(encoding="utf-8"))
        self.pipe = joblib.load(d / "texto_lr.joblib")
        self.clases = list(self.meta["clases"]); self.version = self.meta["version"]
        self.hash = sha256(d / "texto_lr.joblib")

    def predict_proba(self, text: str) -> dict[str, float]:
        from tarea3.data_text import clean
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        p = self.pipe.predict_proba([clean(text, "estandar", ENGLISH_STOP_WORDS)])[0]
        return {c: float(v) for c, v in zip(self.clases, p)}


class ModeloImagen:
    def __init__(self, d: Path = MODELS_DIR):
        from cellpose import models
        self.meta = json.loads((d / "cellpose.json").read_text(encoding="utf-8"))
        self.net = models.CellposeModel(gpu=False, pretrained_model=str(d / self.meta["archivo"]))
        self.version = self.meta["version"]; self.hash = sha256(d / self.meta["archivo"])

    def segment(self, img: np.ndarray) -> np.ndarray:
        m, *_ = self.net.eval(img, channels=[0, 0], diameter=self.meta["diametro"], niter=self.meta["niter"],
                              cellprob_threshold=self.meta["cellprob_threshold"], flow_threshold=self.meta["flow_threshold"])
        return np.asarray(m, np.int32)
