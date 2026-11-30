"""Evalúa (metrics_test.csv) corridas cuyas predicciones se generaron en otro entorno (p. ej. Mask R-CNN en wdsd_mmdet),
y regenera outputs/seg/resumen.csv.

Uso: python evaluar.py --modelo maskrcnn_swint [--seeds 0 1 2]
     python evaluar.py --resumen          (solo resumen.csv)
"""
from __future__ import annotations
import argparse
import common as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", nargs="+", default=[])
    p.add_argument("--seeds", nargs="+", default=None)
    p.add_argument("--resumen", action="store_true")
    a = p.parse_args()
    for m in a.modelo:
        seeds = a.seeds or [d.name[1:] for d in sorted((C.OUT / m).glob("s*")) if d.is_dir()]
        for s in seeds:
            d = C.OUT / m / f"s{s}"
            if not (d / "run.json").exists():
                print(f"{m} s{s}: sin run.json; se salta"); continue
            df = C.evaluate_run(d)
            print(f"{m} s{s}: AP_test={df.ap.mean():.4f} ({len(df)} imágenes)")
    out = C.summarize()
    print(out[["modelo", "semilla", "ap", "ap_ic_lo", "ap_ic_hi"]].to_string() if len(out) else "resumen vacío")


if __name__ == "__main__":
    main()
