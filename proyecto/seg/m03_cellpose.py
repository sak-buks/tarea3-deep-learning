"""Modelo 4 del preregistro: Cellpose (v3.1, modelo `cyto2`), generalista zero-shot vs fine-tuned sobre train.

- zero-shot: `models.Cellpose(model_type="cyto2")`, diámetro estimado por su modelo de tamaño, umbrales por defecto.
  Es determinista: una sola corrida (s0).
- fine-tuned: `train.train_seg` desde cyto2 con los hiperparámetros por defecto de la librería (AdamW, lr 0.005,
  bsize 224, batch 8) y un número fijo de épocas; 3 semillas. Diámetro de evaluación = diam_labels del train.
  Umbrales (cellprob, flow) ajustados en val sobre los mismos flujos.
- Sin HPO: desviación declarada (presupuesto).

Uso: python m03_cellpose.py --modo zeroshot | finetune [--seeds 0 1 2] [--epocas N] [--prueba]
"""
from __future__ import annotations
import argparse, itertools, time
import numpy as np
import common as C

PESOS = C.RAIZ / "salidas" / "seg_pesos"
GRID = [dict(cellprob_threshold=c, flow_threshold=f) for c, f in itertools.product([-1.0, 0.0, 1.0], [0.4, 0.6, 0.8])]
NITER = 200


def flows_of(model, X, diameter=None):
    """Devuelve (dP, cellprob) por imagen a resolución original, y las máscaras con umbrales por defecto."""
    masks, flows = [], []
    for x in X:
        out = model.eval(x, channels=[0, 0], diameter=diameter, niter=NITER)
        masks.append(out[0]); flows.append((out[1][1], out[1][2]))
    return masks, flows


def masks_from_flows(fl, cellprob_threshold=0.0, flow_threshold=0.4):
    import torch
    from cellpose import dynamics
    dP, cp = fl
    m = dynamics.resize_and_compute_masks(dP, cp, niter=NITER, cellprob_threshold=cellprob_threshold,
                                          flow_threshold=flow_threshold, min_size=15, device=torch.device("cuda"))
    m = m[0] if isinstance(m, tuple) else m
    return m.astype(np.int32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def zeroshot(a, log):
    from cellpose import models
    name = ("_prueba_" if a.prueba else "") + "cellpose_cyto2_zeroshot"
    if not a.prueba and C.is_done(name, 0):
        log("ya está hecho"); return
    n = 2 if a.prueba else None
    I, X, _ = C.load_split("test", n)
    C.reset_vram()
    m = models.Cellpose(gpu=True, model_type="cyto2")
    d = C.run_dir(name, 0); probs = {}; diams = []
    t0 = time.time()
    for i, x in zip(I, X):
        masks, flows, _, diam = m.eval(x, channels=[0, 0], diameter=None, niter=NITER)
        C.save_pred(d, i, masks.astype(np.int32)); probs[i] = sigmoid(flows[2]).astype(np.float32); diams.append(float(np.atleast_1d(diam)[0]))
    t_inf = (time.time() - t0) / len(I)
    log(f"{name}: {len(I)} imágenes, {t_inf:.2f} s/imagen, diámetro estimado medio {np.mean(diams):.1f}")
    if a.prueba:
        return
    df = C.evaluate_run(d, probs)
    C.write_run(d, {"modelo": name, "semilla": 0, "hiperparametros": {"model_type": "cyto2", "diameter": "estimado (SizeModel)",
                    "flow_threshold": 0.4, "cellprob_threshold": 0.0, "niter": NITER}, "diametros_estimados": diams,
                    "seg_entreno": 0.0, "seg_inferencia_por_imagen": t_inf, "vram_pico_gb": C.vram_peak_gb(),
                    "n_parametros": int(sum(p.numel() for p in m.cp.net.parameters()))})
    log(f"{name}: AP_test={df.ap.mean():.4f}")
    C.summarize()


def finetune(a, log):
    import torch
    from cellpose import models, train
    name = ("_prueba_" if a.prueba else "") + "cellpose_cyto2_ft"
    n = 2 if a.prueba else None
    _, Xtr, Ytr = C.load_split("train", n)
    _, Xva, Yva = C.load_split("val", n)
    I_te, Xte, _ = C.load_split("test", n)
    for seed in a.seeds:
        if not a.prueba and C.is_done(name, seed):
            log(f"{name} s{seed} ya está hecho; se salta"); continue
        log(f"=== {name} semilla {seed}: {a.epocas} épocas")
        np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        C.reset_vram()
        model = models.CellposeModel(gpu=True, model_type="cyto2")
        PESOS.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        path, tr_loss, te_loss = train.train_seg(model.net, train_data=list(Xtr), train_labels=[y.astype(np.int32) for y in Ytr],
                                                 test_data=list(Xva), test_labels=[y.astype(np.int32) for y in Yva],
                                                 channels=[0, 0], normalize=True, n_epochs=a.epocas, save_path=str(PESOS),
                                                 model_name=f"{name}_s{seed}", min_train_masks=1, save_every=10 ** 6)
        t_train = time.time() - t0
        diam = float(model.net.diam_labels.item())
        log(f"  entrenado en {t_train / 60:.1f} min; diam_labels={diam:.1f}; loss final {tr_loss[-1]:.4f}")
        model = models.CellposeModel(gpu=True, pretrained_model=str(path))
        _, fv = flows_of(model, Xva, diameter=diam)
        res = []
        for g in GRID:
            res.append((g, C.quick_ap(Yva, [masks_from_flows(f, **g) for f in fv])))
        res.sort(key=lambda r: -r[1]); best, ap_val = res[0]
        log(f"  umbrales {best} AP_val={ap_val:.4f}")
        d = C.run_dir(name, seed); probs = {}
        t0 = time.time()
        for i, x in zip(I_te, Xte):
            _, (fl,) = flows_of(model, [x], diameter=diam)
            C.save_pred(d, i, masks_from_flows(fl, **best)); probs[i] = sigmoid(fl[1]).astype(np.float32)
        t_inf = (time.time() - t0) / len(I_te)
        if a.prueba:
            log(f"  prueba OK: {len(I_te)} predicciones en {d}"); continue
        df = C.evaluate_run(d, probs)
        C.write_run(d, {"modelo": name, "semilla": seed, "hiperparametros": {"base": "cyto2", "n_epochs": a.epocas, "learning_rate": 0.005,
                        "weight_decay": 1e-5, "batch_size": 8, "bsize": 224, "optimizador": "AdamW (por defecto cellpose 3)",
                        "diam_labels": diam, "niter": NITER}, "post_proceso": best, "ap_val": ap_val,
                        "rejilla_post": [{"cfg": c, "ap_val": v} for c, v in res], "seg_entreno": t_train, "epocas": a.epocas,
                        "curvas": {"loss": [float(x) for x in tr_loss], "val_loss": [float(x) for x in te_loss]},
                        "seg_inferencia_por_imagen": t_inf, "vram_pico_gb": C.vram_peak_gb(),
                        "n_parametros": int(sum(p.numel() for p in model.net.parameters())), "pesos": str(path)})
        log(f"  {name} s{seed}: AP_test={df.ap.mean():.4f}")
        del model; torch.cuda.empty_cache()
    if not a.prueba:
        C.summarize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modo", choices=["zeroshot", "finetune"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epocas", type=int, default=100)
    p.add_argument("--prueba", action="store_true")
    a = p.parse_args()
    if a.prueba:
        a.seeds, a.epocas = [0], 2
    log = C.Log(C.OUT / f"cellpose_cyto2_{a.modo}" / f"log{'_prueba' if a.prueba else ''}.txt") if a.modo == "zeroshot" else \
        C.Log(C.OUT / "cellpose_cyto2_ft" / f"log{'_prueba' if a.prueba else ''}.txt")
    log(f"Inicio {vars(a)}")
    C.build_cache()
    (zeroshot if a.modo == "zeroshot" else finetune)(a, log)


if __name__ == "__main__":
    main()
