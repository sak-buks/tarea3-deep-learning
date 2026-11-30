"""Utilidades comunes de la parte de segmentación (Tarea 3, sección 4.8).

- Datos: imágenes uint8 y mapas de etiquetas uint16 en caché (.npz por imagen) a partir de `tarea3.data_seg`.
- Split fijo: `proyecto/outputs/seg_splits.csv` (432/87/87).
- Formato común de salida por corrida: outputs/seg/<modelo>/s<semilla>/{pred_test/<id>.npz, metrics_test.csv, run.json}.

Este módulo solo depende de numpy/pandas/cv2 para que también pueda importarse desde el entorno de mmdet;
la evaluación (sklearn/skimage) se importa de forma perezosa.
"""
from __future__ import annotations
import json, os, platform, sys, time
from importlib import metadata
from pathlib import Path
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
PROY = AQUI.parent                                   # proyecto/
RAIZ = PROY.parent                                   # Tareas/3
os.environ.setdefault("TAREA3_DATA", str(RAIZ / "sartorious" / "data"))
sys.path.insert(0, str(PROY / "src"))

from tarea3 import data_seg  # noqa: E402

OUT = PROY / "outputs" / "seg"
CACHE = Path(os.environ["TAREA3_DATA"]) / "cache"
SPLITS = PROY / "outputs" / "seg_splits.csv"
SHAPE = data_seg.SHAPE                               # (520, 704)


# ----------------------------------------------------------------------------- datos
def splits() -> pd.DataFrame:
    return pd.read_csv(SPLITS)


def ids(split: str, n: int | None = None) -> list[str]:
    s = splits()
    out = s.loc[s.split == split, "id_imagen"].tolist()
    return out[:n] if n else out


def cell_types() -> dict:
    s = splits()
    return dict(zip(s.id_imagen, s.cell_type))


def _cache_file(img_id: str) -> Path:
    return CACHE / f"{img_id}.npz"


def read_image(img_id: str) -> np.ndarray:
    """Igual que data_seg.read_image, pero con imdecode: cv2.imread falla en Windows con rutas no ASCII («Maestría»)."""
    import cv2
    im = cv2.imdecode(np.fromfile(str(data_seg.SART / "train" / f"{img_id}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(img_id)
    return im if im.ndim == 2 else im[..., 0]


def build_cache() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for i in splits().id_imagen:
        f = _cache_file(i)
        if not f.exists():
            img = read_image(i).astype(np.uint8)
            lbl = data_seg.label_map(i).astype(np.uint16)
            np.savez_compressed(f, img=img, lbl=lbl)


def load(img_id: str) -> tuple[np.ndarray, np.ndarray]:
    f = _cache_file(img_id)
    if not f.exists():
        build_cache()
    d = np.load(f)
    return d["img"], d["lbl"]


def load_split(split: str, n: int | None = None):
    I = ids(split, n)
    imgs, lbls = zip(*(load(i) for i in I))
    return I, np.stack(imgs), np.stack(lbls)


# ----------------------------------------------------------------------------- salidas
def run_dir(model: str, seed: int | str) -> Path:
    d = OUT / model / f"s{seed}"
    (d / "pred_test").mkdir(parents=True, exist_ok=True)
    return d


def save_pred(d: Path, img_id: str, lbl: np.ndarray, scores: np.ndarray | None = None) -> None:
    lbl = relabel_sequential(lbl)
    kw = {"lbl": lbl.astype(np.uint16)}
    if scores is not None:
        kw["scores"] = np.asarray(scores, np.float32)   # scores[k-1] = score de la instancia k
    np.savez_compressed(d / "pred_test" / f"{img_id}.npz", **kw)


def relabel_sequential(lbl: np.ndarray) -> np.ndarray:
    u, inv = np.unique(lbl, return_inverse=True)
    inv = inv.reshape(lbl.shape)
    return inv if u[0] == 0 else inv + 1


def lib_versions(extra=()) -> dict:
    rep = {"python": platform.python_version(), "platform": platform.platform()}
    for p in ("numpy", "pandas", "scipy", "scikit-image", "scikit-learn", "opencv-python-headless", "opencv-python",
              "torch", "torchvision", "keras", "cellpose", "segment-anything", "mmdet", "mmcv", "mmengine", "optuna", *extra):
        try:
            rep[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch
        rep["cuda"] = torch.version.cuda
        rep["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    return rep


def vram_peak_gb() -> float | None:
    try:
        import torch
        return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    except ImportError:
        return None


def reset_vram():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def write_run(d: Path, info: dict) -> None:
    info = {**info, "versiones": lib_versions(), "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}
    (d / "run.json").write_text(json.dumps(info, indent=1, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def is_done(model: str, seed) -> bool:
    d = OUT / model / f"s{seed}"
    return (d / "metrics_test.csv").exists() and (d / "run.json").exists()


class Log:
    def __init__(self, path: Path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ----------------------------------------------------------------------------- evaluación
def quick_ap(gt_lbls, pr_lbls) -> float:
    """AP@[.5:.95] (sartorius_score) medio por imagen; para HPO y ajuste de post-proceso en val."""
    from tarea3.metrics_seg import sartorius_score
    return float(np.mean([sartorius_score(g, p) for g, p in zip(gt_lbls, pr_lbls)]))


def evaluate_run(d: Path, probs: dict | None = None) -> pd.DataFrame:
    """Evalúa todas las predicciones de test de una corrida contra la referencia y escribe metrics_test.csv."""
    from tarea3.metrics_seg import evaluate_image
    ct = cell_types(); rows = []
    for i in ids("test"):
        f = d / "pred_test" / f"{i}.npz"
        if not f.exists():
            raise FileNotFoundError(f"falta la predicción {f}")
        pr = np.load(f)["lbl"].astype(np.int32)
        _, gt = load(i)
        p = None if probs is None else probs.get(i)
        r = evaluate_image(gt.astype(np.int32), pr, prob=None if p is None else p.astype(np.float32))
        rows.append({"image_id": i, "cell_type": ct[i], **r, "count_abs_err": abs(r["count_pred"] - r["count_gt"])})
    df = pd.DataFrame(rows)
    df.to_csv(d / "metrics_test.csv", index=False)
    return df


def summarize() -> pd.DataFrame:
    """outputs/seg/resumen.csv: modelo × semilla × métricas medias, con IC bootstrap 95 % del AP."""
    from tarea3.stats import bootstrap_ci
    rows = []
    for f in sorted(OUT.glob("*/s*/metrics_test.csv")):
        df = pd.read_csv(f)
        model, seed = f.parent.parent.name, f.parent.name[1:]
        num = df.select_dtypes("number").mean().to_dict()
        r = {"modelo": model, "semilla": seed, "n_imagenes": len(df), **num}
        for m in ("ap", "pq", "aji", "dice"):
            if m in df:
                est, lo, hi = bootstrap_ci(df[m].values)
                r[f"{m}_ic_lo"], r[f"{m}_ic_hi"] = lo, hi
        for c, g in df.groupby("cell_type"):
            r[f"ap_{c}"] = g.ap.mean()
        rj = f.parent / "run.json"
        if rj.exists():
            j = json.loads(rj.read_text(encoding="utf-8"))
            for k in ("seg_entreno", "seg_inferencia_por_imagen", "vram_pico_gb", "n_parametros"):
                r[k] = j.get(k)
        rows.append(r)
    out = pd.DataFrame(rows)
    if len(out):
        out.to_csv(OUT / "resumen.csv", index=False)
    return out


def best_config(model: str) -> dict | None:
    f = OUT / model / "hpo" / "best.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


# ----------------------------------------------------------------------------- utilidades de instancias
def masks_to_label(masks, scores, min_area: int = 0):
    """Lista de máscaras binarias + scores -> mapa de etiquetas sin solapes (prevalece mayor score) y scores por etiqueta."""
    lbl = np.zeros(SHAPE, np.int32); out_scores = []
    if len(scores) == 0:
        return lbl, np.zeros(0, np.float32)
    masks = np.asarray(masks, dtype=bool) if not isinstance(masks, np.ndarray) else masks.astype(bool, copy=False)
    rows, cols = masks.any(axis=2), masks.any(axis=1)             # cajas de todas las máscaras de una vez
    k = 0
    for j in np.argsort(-np.asarray(scores)):
        r, c = np.flatnonzero(rows[j]), np.flatnonzero(cols[j])
        if len(r) == 0:
            continue
        r0, r1, c0, c1 = r[0], r[-1] + 1, c[0], c[-1] + 1
        sub = lbl[r0:r1, c0:c1]
        m = masks[j, r0:r1, c0:c1] & (sub == 0)
        if m.sum() <= max(min_area, 0):
            continue
        k += 1; sub[m] = k; out_scores.append(float(scores[j]))
    return lbl, np.asarray(out_scores, np.float32)


def remove_small(lbl: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0:
        return lbl
    cnt = np.bincount(lbl.ravel())
    small = np.where(cnt < min_area)[0]
    small = small[small > 0]
    if len(small):
        lbl = lbl.copy(); lbl[np.isin(lbl, small)] = 0
    return relabel_sequential(lbl)
