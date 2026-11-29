"""RLE (convención Sartorius: 1-indexado, orden por filas) y mapas de etiquetas.

Supuestos documentados: el aplanado es en orden C (por filas), verificado visualmente en el EDA;
los solapes entre instancias se resuelven a favor de la primera instancia listada.
"""
from __future__ import annotations
import numpy as np


def rle_decode(rle: str, shape: tuple) -> np.ndarray:
    """RLE -> máscara binaria (alto, ancho). Lanza ValueError si el RLE sale de la imagen."""
    mask = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        s = np.asarray(rle.split(), dtype=np.int64)
        if len(s) % 2:
            raise ValueError("RLE con número impar de valores")
        starts, lengths = s[0::2] - 1, s[1::2]
        if (starts < 0).any() or (starts + lengths > mask.size).any():
            raise ValueError("RLE fuera de los límites de la imagen")
        for a, l in zip(starts, lengths):
            mask[a:a + l] = 1
    return mask.reshape(shape)


def rle_encode(mask: np.ndarray) -> str:
    """Máscara binaria -> RLE 1-indexado."""
    pixels = np.concatenate([[0], mask.flatten().astype(np.uint8), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


def instances_to_label_map(rles, shape) -> np.ndarray:
    """Lista de RLE -> mapa de etiquetas (0 = fondo). Solapes: prevalece la primera instancia."""
    lbl = np.zeros(shape, dtype=np.int32)
    for i, r in enumerate(rles, start=1):
        m = rle_decode(r, shape).astype(bool)
        lbl[m & (lbl == 0)] = i
    return lbl


def label_map_to_rles(lbl: np.ndarray) -> list[str]:
    return [rle_encode(lbl == i) for i in np.unique(lbl) if i != 0]
