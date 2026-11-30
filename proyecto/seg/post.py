"""Post-proceso de mapas de probabilidad semánticos a instancias, y ajuste de sus parámetros en val (en paralelo)."""
from __future__ import annotations
import itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import ndimage as ndi
import common  # noqa: F401  (configura sys.path para `tarea3` también en los procesos hijos)
from common import remove_small


def targets_3class(lbl: np.ndarray) -> np.ndarray:
    """0 = fondo, 1 = interior, 2 = borde (borde interno de cada instancia; separa células en contacto)."""
    from skimage.segmentation import find_boundaries
    border = find_boundaries(lbl, mode="inner") & (lbl > 0)
    t = np.zeros(lbl.shape, np.uint8)
    t[lbl > 0] = 1
    t[border] = 2
    return t


def targets_2class(lbl: np.ndarray) -> np.ndarray:
    return (lbl > 0).astype(np.uint8)


def to_instances(prob: np.ndarray, t_fg=0.5, h=1.0, min_area=15, use_hmax=True) -> np.ndarray:
    """prob: (H, W, C) con C = 3 (fondo, interior, borde) o C = 2 (fondo, célula).

    - fg = 1 - p_fondo > t_fg
    - 3 clases: núcleo = p_interior > 0.5; marcadores = h-maxima de la distancia al borde del núcleo (o sus componentes
      conexas si use_hmax=False); watershed sobre 1 - p_interior dentro de fg.
    - 2 clases: marcadores = h-maxima de la distancia de fg; watershed sobre -distancia.
    """
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    fg = (1.0 - prob[..., 0]) > t_fg
    if prob.shape[-1] >= 3:
        core = (prob[..., 1] > 0.5) & fg
        if use_hmax:
            dist = ndi.gaussian_filter(ndi.distance_transform_edt(core), 0.7)
            markers = ndi.label(h_maxima(dist, h) & core)[0]
        else:
            markers = ndi.label(core)[0]
        elev = 1.0 - prob[..., 1]
    else:
        dist = ndi.gaussian_filter(ndi.distance_transform_edt(fg), 0.7)
        markers = ndi.label(h_maxima(dist, h) & fg)[0] if use_hmax else ndi.label(fg)[0]
        elev = -dist
    lbl = watershed(elev, markers, mask=fg).astype(np.int32)
    return remove_small(lbl, min_area)


def default_grid(use_hmax=True):
    hs = [0.5, 1.0, 2.0] if use_hmax else [0.0]
    return [dict(t_fg=t, h=h, min_area=m, use_hmax=use_hmax) for t, h, m in itertools.product([0.4, 0.5, 0.6], hs, [10, 25])]


def _eval_image(args):
    prob, gt, grid, fn = args
    from tarea3.metrics_seg import sartorius_score
    prob = prob.astype(np.float32)
    return [sartorius_score(gt, fn(prob, **g)) for g in grid]


def tune(probs, gts, grid, fn=to_instances, workers=6):
    """Devuelve (mejor_cfg, ap_val, lista de (cfg, ap)) eligiendo por AP medio en val."""
    with ProcessPoolExecutor(workers) as ex:
        per_img = list(ex.map(_eval_image, [(p, g, grid, fn) for p, g in zip(probs, gts)], chunksize=4))
    ap = np.mean(np.asarray(per_img), axis=0)
    res = sorted(zip(grid, ap.tolist()), key=lambda r: -r[1])
    return res[0][0], res[0][1], res
