"""Carga del dataset Sartorius: imágenes, mapas de etiquetas y tabla estructurada por imagen e instancia."""
from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from .rle import instances_to_label_map, rle_decode

DATA = Path(os.environ.get("TAREA3_DATA", "data"))
SART = DATA / "sartorius"
SHAPE = (520, 704)


def read_annotations() -> pd.DataFrame:
    return pd.read_csv(SART / "train.csv")


def read_image(img_id: str) -> np.ndarray:
    import cv2
    im = cv2.imread(str(SART / "train" / f"{img_id}.png"), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(img_id)
    return im if im.ndim == 2 else im[..., 0]


@lru_cache(maxsize=None)
def _ann_by_id():
    return {k: g.annotation.tolist() for k, g in read_annotations().groupby("id")}


def label_map(img_id: str) -> np.ndarray:
    return instances_to_label_map(_ann_by_id()[img_id], SHAPE)


def image_table(ann: pd.DataFrame | None = None) -> pd.DataFrame:
    ann = read_annotations() if ann is None else ann
    g = ann.groupby("id")
    t = g.agg(cell_type=("cell_type", "first"), sample_id=("sample_id", "first"), plate_time=("plate_time", "first"),
              sample_date=("sample_date", "first"), elapsed=("elapsed_timedelta", "first"),
              width=("width", "first"), height=("height", "first"), n_instancias=("annotation", "size")).reset_index()
    t["ruta_imagen"] = [str(SART / "train" / f"{i}.png") for i in t.id]
    return t.rename(columns={"id": "id_imagen"})


def instance_table(ann: pd.DataFrame | None = None) -> pd.DataFrame:
    """Una fila por instancia con área, perímetro, excentricidad y solidez (skimage.regionprops)."""
    from skimage.measure import regionprops, label as cc_label
    ann = read_annotations() if ann is None else ann
    rows = []
    for (img, ct), g in ann.groupby(["id", "cell_type"]):
        for k, r in enumerate(g.annotation):
            m = rle_decode(r, SHAPE)
            n_frag = int(cc_label(m).max())
            p = regionprops(m.astype(np.uint8))[0]
            rows.append(dict(id_imagen=img, cell_type=ct, inst=k, area=int(p.area), perimetro=float(p.perimeter),
                             excentricidad=float(p.eccentricity), solidez=float(p.solidity), fragmentos=n_frag,
                             bbox_h=p.bbox[2] - p.bbox[0], bbox_w=p.bbox[3] - p.bbox[1]))
    return pd.DataFrame(rows)
