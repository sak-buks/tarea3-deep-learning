"""Calibración de las probabilidades de píxel de U-Net++ (3 semillas; pesos ya entrenados, sin reentrenar).

p(célula) = 1 - p(fondo) de la salida softmax (media de las 4 cabezas). Se ajusta una temperatura sobre el logit de
p(célula) usando SOLO validación y se evalúa en test: ECE (15 bins), Brier y NLL por imagen (media [IC 95 %] bootstrap)
antes y después, más el diagrama de confiabilidad (semilla 0). Para acotar el costo se muestrean 20 000 píxeles por imagen
(semilla fija). Salidas: outputs/seg/estadistica/calibracion_unetpp.csv/.json y book/figures/seg_calibracion_unetpp.png
"""
from __future__ import annotations
import json, os
os.environ.setdefault("KERAS_BACKEND", "torch")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
import common as C
import m02_unetpp as U
from m07_extras import load_unetpp
from tarea3.calib import binary_ece
from tarea3.stats import bootstrap_ci

N_PX = 20_000; EPS = 1e-6


def muestras(split, seed_model):
    I, X, Y = C.load_split(split)
    m, cfg, pp, rj = load_unetpp(seed_model)
    P = U.predict(m, X)
    rng = np.random.default_rng(0); out = []
    for i, p, y in zip(I, P, Y):
        q = 1.0 - p[..., 0].astype(np.float32); g = (y > 0).ravel(); q = q.ravel()
        idx = rng.choice(q.size, min(N_PX, q.size), replace=False)
        out.append((i, np.clip(q[idx], EPS, 1 - EPS), g[idx].astype(np.float32)))
    del m
    return out


def logit(p):
    return np.log(p) - np.log1p(-p)


def scale(p, T):
    return 1.0 / (1.0 + np.exp(-logit(p) / T))


def nll(p, y):
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_T(val):
    p = np.concatenate([v[1] for v in val]); y = np.concatenate([v[2] for v in val])
    return float(minimize_scalar(lambda T: nll(np.clip(scale(p, T), EPS, 1 - EPS), y), bounds=(0.05, 10), method="bounded").x)


def main():
    filas, resumen, curva = [], {}, None
    for s in (0, 1, 2):
        val, te = muestras("val", s), muestras("test", s)
        T = fit_T(val); resumen[f"s{s}"] = {"T": T}
        for i, p, y in te:
            pc = np.clip(scale(p, T), EPS, 1 - EPS)
            filas.append(dict(semilla=s, image_id=i, ece=binary_ece(p, y), ece_T=binary_ece(pc, y),
                              brier=float(np.mean((p - y) ** 2)), brier_T=float(np.mean((pc - y) ** 2)), nll=nll(p, y), nll_T=nll(pc, y),
                              acc=float(np.mean((p > .5) == y)), acc_T=float(np.mean((pc > .5) == y))))
        if s == 0:
            curva = (np.concatenate([v[1] for v in te]), np.concatenate([v[2] for v in te]), T)
    df = pd.DataFrame(filas); OUTD = C.OUT / "estadistica"; OUTD.mkdir(exist_ok=True)
    df.to_csv(OUTD / "calibracion_unetpp.csv", index=False)
    pi = df.groupby("image_id").mean(numeric_only=True)
    for c in ["ece", "ece_T", "brier", "brier_T", "nll", "nll_T", "acc", "acc_T"]:
        e, lo, hi = bootstrap_ci(pi[c].values); resumen[c] = {"media": e, "ic": [lo, hi]}
    json.dump(resumen, open(OUTD / "calibracion_unetpp.json", "w"), indent=1)
    # diagrama de confiabilidad (semilla 0, test)
    p, y, T = curva; bins = np.linspace(0, 1, 16)
    fig, ax = plt.subplots(figsize=(5, 5)); ax.plot([0, 1], [0, 1], "k--", lw=1)
    for q, lab in [(p, "sin calibrar"), (scale(p, T), f"temperatura T={T:.2f}")]:
        k = np.digitize(q, bins[1:-1]); xs = [q[k == b].mean() for b in range(15) if (k == b).any()]
        ys = [y[k == b].mean() for b in range(15) if (k == b).any()]; ax.plot(xs, ys, "o-", label=lab)
    ax.set_xlabel("probabilidad predicha de célula"); ax.set_ylabel("frecuencia observada"); ax.legend()
    ax.set_title("U-Net++: confiabilidad de píxel (test, s0)"); plt.tight_layout()
    plt.savefig(C.PROY / "book" / "figures" / "seg_calibracion_unetpp.png", dpi=110); plt.close()
    print(json.dumps(resumen, indent=1))


if __name__ == "__main__":
    main()
