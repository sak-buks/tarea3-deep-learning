"""Modelo 0 (baseline clásico): Otsu adaptativo + watershed. Solo CPU.

Imagen de contraste de fase: se resta el fondo (desenfoque gaussiano grande) y se umbraliza con Otsu la
desviación absoluta suavizada; luego transformada de distancia, marcadores por h-maxima y watershed.
Los parámetros (sigma de suavizado, h, área mínima) se eligen por rejilla en val (AP), nunca en test.

Uso: python m01_otsu_watershed.py [--n N]   (N imágenes por split, para pruebas)
"""
from __future__ import annotations
import argparse, itertools, json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import common as C

MODEL = "otsu_watershed"


def segment(img, sigma=1.5, h=1.0, min_area=20, bg_sigma=25):
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu, gaussian
    from skimage.morphology import h_maxima, remove_small_objects
    from skimage.segmentation import watershed
    x = img.astype(np.float32)
    dev = np.abs(x - ndi.gaussian_filter(x, bg_sigma))
    dev = gaussian(dev, sigma)
    fg = dev > threshold_otsu(dev)
    fg = ndi.binary_fill_holes(ndi.binary_opening(fg, iterations=1))
    fg = remove_small_objects(fg, min_area)
    dist = ndi.distance_transform_edt(fg)
    dist = ndi.gaussian_filter(dist, 1.0)
    markers = ndi.label(h_maxima(dist, h))[0]
    lbl = watershed(-dist, markers, mask=fg)
    return C.remove_small(lbl.astype(np.int32), min_area)


def _ap_cfg(args):
    cfg, imgs, gts = args
    preds = [segment(im, **cfg) for im in imgs]
    return cfg, C.quick_ap(gts, preds)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--n", type=int, default=None); p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    d = C.run_dir(MODEL, 0); log = C.Log(d / "log.txt")
    C.build_cache()
    _, Xv, Yv = C.load_split("val", a.n)
    grid = [dict(sigma=s, h=h, min_area=m) for s, h, m in itertools.product([1.0, 2.0, 3.0], [1.0, 3.0, 6.0], [15, 40])]
    log(f"Rejilla de {len(grid)} configuraciones sobre {len(Xv)} imágenes de val")
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_ap_cfg, [(g, list(Xv), list(Yv)) for g in grid]))
    res.sort(key=lambda r: -r[1])
    for cfg, ap in res:
        log(f"  {cfg} AP_val={ap:.4f}")
    best, best_ap = res[0]
    t_fit = time.time() - t0
    log(f"Mejor: {best} AP_val={best_ap:.4f}")
    I, Xt, _ = C.load_split("test", a.n)
    t0 = time.time()
    for i, im in zip(I, Xt):
        C.save_pred(d, i, segment(im, **best))
    t_inf = (time.time() - t0) / len(I)
    if a.n:
        log(f"Prueba con {a.n} imágenes OK (no se evalúa test)"); return
    df = C.evaluate_run(d)
    C.write_run(d, {"modelo": MODEL, "semilla": 0, "hiperparametros": best, "ap_val": best_ap,
                    "rejilla": [{"cfg": c, "ap_val": v} for c, v in res], "seg_entreno": t_fit,
                    "seg_inferencia_por_imagen": t_inf, "vram_pico_gb": None, "n_parametros": 0,
                    "nota": "Determinista: una sola 'semilla'."})
    log(f"AP_test={df.ap.mean():.4f}  ({len(df)} imágenes)")


if __name__ == "__main__":
    main()
