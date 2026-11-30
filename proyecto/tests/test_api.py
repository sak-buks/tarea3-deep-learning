"""Pruebas de la API con modelos falsos (no requieren pesos): esquema, validación de entradas, 503 sin modelo, imagen."""
import io
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.main import app


class TextoFalso:
    version, hash, meta = "falso-1", "0" * 16, {"info": {"modelo": "falso"}}

    def predict_proba(self, text):
        return {"HR": 0.7, "CHEF": 0.3}


class ImagenFalsa:
    version, hash, meta = "falso-img", "1" * 16, {"info": {}}

    def segment(self, img):
        lbl = np.zeros(img.shape, np.int32); lbl[2:6, 2:6] = 1; lbl[10:14, 10:14] = 2
        return lbl


@pytest.fixture
def client():
    app.state.texto, app.state.imagen = TextoFalso(), ImagenFalsa()
    with TestClient(app) as c:
        yield c
    app.state.texto = app.state.imagen = None


def test_health_ready_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200
    assert client.get("/model_info").json()["texto"]["version"] == "falso-1"


def test_predict_text_schema(client):
    r = client.post("/predict_text", json={"text": "human resources manager"}).json()
    assert r["label"] == "HR" and abs(sum(r["probabilities"].values()) - 1) < 1e-9
    assert set(r) == {"label", "probabilities", "model_version", "request_id", "latency_ms"}


def test_predict_text_validation(client):
    assert client.post("/predict_text", json={"text": ""}).status_code == 422
    assert client.post("/predict_text", json={}).status_code == 422


def test_predict_image_rle(client):
    from PIL import Image
    buf = io.BytesIO(); Image.fromarray(np.zeros((20, 20), np.uint8)).save(buf, format="PNG")
    r = client.post("/predict_image", files={"file": ("x.png", buf.getvalue(), "image/png")}).json()
    assert r["n_instancias"] == 2 and r["alto"] == 20 and len(r["rles"]) == 2


def test_predict_image_invalida(client):
    assert client.post("/predict_image", files={"file": ("x.png", b"no es imagen", "image/png")}).status_code == 422


def test_sin_modelo_503():
    app.state.texto = app.state.imagen = None
    c = TestClient(app)  # sin context manager: no dispara la carga de modelos
    assert c.post("/predict_text", json={"text": "hola"}).status_code == 503
    assert c.get("/ready").status_code == 503
