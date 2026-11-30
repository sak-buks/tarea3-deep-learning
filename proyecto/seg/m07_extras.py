"""Análisis adicionales (punto 8, solo si sobra tiempo), todos con U-Net++ y la mejor configuración del HPO.

  --modo loco        leave-one-cell-type-out: se entrena sin un tipo celular (train y val sin él) y se evalúa en todo
                     test (filtrar por cell_type para ver el tipo excluido). 1 semilla por tipo.
  --modo robustez    perturbaciones de test (desenfoque, ruido, contraste) sobre los modelos U-Net++ ya entrenados
                     (pesos de las 3 semillas), con su mismo post-proceso.
  --modo tta         TTA diedral (8 transformaciones) + incertidumbre (entropía predictiva media por imagen) y su
                     correlación de Spearman con el AP por imagen.
  --modo eficiencia  tabla outputs/seg/eficiencia.csv: parámetros, FLOPs (torch.utils.flop_counter, imagen 520x704),
                     latencia por imagen, VRAM pico y tiempo de entrenamiento, a partir de run.json y de mediciones.
"""
from __future__ import annotations
import argparse, json, os, time
os.environ.setdefault("KERAS_BACKEND", "torch")
import numpy as np
import pandas as pd
import common as C
import post
import m02_unetpp as U

PERTS = {"blur_s2": ("blur", 2.0), "ruido_s10": ("ruido", 10.0), "contraste_x0.6": ("contraste", 0.6)}


def perturb(x, kind, v, rng):
    from scipy import ndimage as ndi
    x = x.astype(np.float32)
    if kind == "blur":
        y = ndi.gaussian_filter(x, v)
    elif kind == "ruido":
        y = x + rng.normal(0, v, x.shape)
    else:
        y = (x - x.mean()) * v + x.mean()
    return np.clip(y, 0, 255).astype(np.uint8)


def load_unetpp(seed, name="unetpp"):
    import keras
    keras.mixed_precision.set_dtype_policy("mixed_bfloat16")
    rj = json.loads((C.OUT / name / f"s{seed}" / "run.json").read_text(encoding="utf-8"))
    cfg = rj["hiperparametros"]
    m = U.build(cfg["n_clases"], cfg["f"])
    m.load_weights(rj["pesos"])
    return m, cfg, rj["post_proceso"], rj


def eval_preds(name, seed, I, preds, probs, info):
    d = C.run_dir(name, seed)
    for i, p in zip(I, preds):
        C.save_pred(d, i, p)
    df = C.evaluate_run(d, probs)
    C.write_run(d, info)
    return df


def loco(a, log):
    import torch
    s = C.splits(); ct = C.cell_types()
    cfg = U.full_cfg()
    I_te, Xte, _ = C.load_split("test")
    for tipo in ["astro", "cort", "shsy5y"]:
        name = f"unetpp_loco_sin_{tipo}"
        if C.is_done(name, 0):
            log(f"{name} ya está hecho"); continue
        tr = [i for i in C.ids("train") if ct[i] != tipo]; va = [i for i in C.ids("val") if ct[i] != tipo]
        Xtr, Ytr = map(np.stack, zip(*(C.load(i) for i in tr))); Xva, Yva = map(np.stack, zip(*(C.load(i) for i in va)))
        data = (Xtr, np.stack([post.targets_3class(y) for y in Ytr]), Xva, np.stack([post.targets_3class(y) for y in Yva]))
        log(f"=== {name}: train {len(tr)}, val {len(va)}")
        model, info = U.train(cfg, 0, data, a.max_min, a.epochs, U.STEPS, log=log)
        pv = U.predict(model, Xva)
        best_pp, ap_val, _ = post.tune(list(pv), list(Yva), post.default_grid(True))
        t0 = time.time(); pt = U.predict(model, Xte)
        preds = [post.to_instances(p.astype(np.float32), **best_pp) for p in pt]
        df = eval_preds(name, 0, I_te, preds, {i: 1 - p[..., 0].astype(np.float32) for i, p in zip(I_te, pt)},
                        {"modelo": name, "semilla": 0, "tipo_excluido": tipo, "hiperparametros": cfg, "post_proceso": best_pp,
                         "ap_val": ap_val, **info, "seg_inferencia_por_imagen": (time.time() - t0) / len(I_te)})
        log(f"  {name}: AP test excluido ({tipo}) = {df[df.cell_type == tipo].ap.mean():.4f}; resto = {df[df.cell_type != tipo].ap.mean():.4f}")
        del model; torch.cuda.empty_cache()


def robustez(a, log):
    I_te, Xte, _ = C.load_split("test")
    for seed in a.seeds:
        if not C.is_done("unetpp", seed):
            log(f"unetpp s{seed} no existe; se salta"); continue
        model, cfg, pp, _ = load_unetpp(seed)
        for pname, (kind, v) in PERTS.items():
            name = f"unetpp_pert_{pname}"
            if C.is_done(name, seed):
                continue
            rng = np.random.default_rng(seed)
            Xp = np.stack([perturb(x, kind, v, rng) for x in Xte])
            pt = U.predict(model, Xp)
            preds = [post.to_instances(p.astype(np.float32), **pp) for p in pt]
            df = eval_preds(name, seed, I_te, preds, {i: 1 - p[..., 0].astype(np.float32) for i, p in zip(I_te, pt)},
                            {"modelo": name, "semilla": seed, "perturbacion": {"tipo": kind, "valor": v}, "modelo_base": f"unetpp/s{seed}",
                             "post_proceso": pp, "seg_entreno": 0.0})
            log(f"  {name} s{seed}: AP_test={df.ap.mean():.4f}")


def tta(a, log):
    from scipy.stats import spearmanr
    I_te, Xte, _ = C.load_split("test")
    for seed in a.seeds:
        name = "unetpp_tta"
        if not C.is_done("unetpp", seed) or C.is_done(name, seed):
            continue
        model, cfg, pp, _ = load_unetpp(seed)
        t0 = time.time(); acc = None
        for k in range(8):
            rot, flip = k % 4, k >= 4
            Xt = np.stack([np.rot90(x[:, ::-1] if flip else x, rot) for x in Xte])
            pt = U.predict(model, list(Xt)) if rot % 2 else U.predict(model, Xt)
            back = np.stack([(lambda q: q[:, ::-1] if flip else q)(np.rot90(p.astype(np.float32), -rot)) for p in pt])
            acc = back if acc is None else acc + back
        prob = acc / 8
        ent = -(prob * np.log(np.clip(prob, 1e-6, 1))).sum(-1)
        preds = [post.to_instances(p, **pp) for p in prob]
        unc = [float(e[(1 - p[..., 0]) > 0.5].mean()) if ((1 - p[..., 0]) > 0.5).any() else 0.0 for e, p in zip(ent, prob)]
        df = eval_preds(name, seed, I_te, preds, {i: 1 - p[..., 0] for i, p in zip(I_te, prob)},
                        {"modelo": name, "semilla": seed, "modelo_base": f"unetpp/s{seed}", "post_proceso": pp, "seg_entreno": 0.0,
                         "seg_inferencia_por_imagen": (time.time() - t0) / len(I_te),
                         "entropia_media_por_imagen": dict(zip(I_te, unc))})
        rho = spearmanr(unc, df.ap.values)
        rj = json.loads((C.run_dir(name, seed) / "run.json").read_text(encoding="utf-8"))
        rj["spearman_entropia_vs_ap"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
        (C.run_dir(name, seed) / "run.json").write_text(json.dumps(rj, indent=1), encoding="utf-8")
        log(f"  {name} s{seed}: AP_test={df.ap.mean():.4f}; Spearman(entropía, AP) = {rho.statistic:.3f} (p={rho.pvalue:.3g})")


def flops_torch(module, x):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        module(x)
    return int(fc.get_total_flops())


def eficiencia(a, log):
    import torch
    rows = []
    for rj in sorted(C.OUT.glob("*/s0/run.json")):
        j = json.loads(rj.read_text(encoding="utf-8"))
        rows.append({"modelo": j.get("modelo"), "n_parametros": j.get("n_parametros"), "seg_entreno_s0": j.get("seg_entreno"),
                     "seg_inferencia_por_imagen": j.get("seg_inferencia_por_imagen"), "vram_pico_gb": j.get("vram_pico_gb")})
    df = pd.DataFrame(rows)
    fl = {}
    try:
        if C.is_done("unetpp", 0):
            m, *_ = load_unetpp(0)
            fl["unetpp"] = flops_torch(m, torch.zeros(1, 528, 704, 1, device="cuda"))
    except Exception as e:
        log(f"FLOPs unetpp: {e}")
    try:
        import m04_hovernet as H
        net = H.build(pretrained=False).cuda().eval(); fl["hovernet"] = flops_torch(net, torch.zeros(1, 3, 544, 704, device="cuda"))
    except Exception as e:
        log(f"FLOPs hovernet: {e}")
    try:
        from cellpose import models
        cp = models.CellposeModel(gpu=True, model_type="cyto2")
        fl["cellpose"] = flops_torch(cp.net, torch.zeros(1, 2, 224, 224, device="cuda")) * int(np.ceil(520 / 224 * 1.1) * np.ceil(704 / 224 * 1.1))
    except Exception as e:
        log(f"FLOPs cellpose: {e}")
    try:
        import m06_sam as S
        sam = S.load_sam(); fl["sam_encoder"] = flops_torch(sam.image_encoder, torch.zeros(1, 3, 1024, 1024, device="cuda"))
    except Exception as e:
        log(f"FLOPs SAM: {e}")
    def key(m):
        m = str(m)
        for k in ("unetpp", "hovernet", "cellpose", "sam"):
            if m.startswith(k):
                return "sam_encoder" if k == "sam" else k
        return None
    df["gflops_por_imagen"] = [fl.get(key(m), np.nan) / 1e9 if key(m) else np.nan for m in df.modelo]
    df.to_csv(C.OUT / "eficiencia.csv", index=False)
    log(df.to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modo", choices=["loco", "robustez", "tta", "eficiencia"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--max-min", type=float, default=90.0)
    a = p.parse_args()
    log = C.Log(C.OUT / "extras" / f"log_{a.modo}.txt")
    log(f"Inicio {vars(a)}")
    {"loco": loco, "robustez": robustez, "tta": tta, "eficiencia": eficiencia}[a.modo](a, log)
    C.summarize()


if __name__ == "__main__":
    main()
