"""Modelo 3 del preregistro: U-Net++ propio en Keras 3 (backend PyTorch) con supervisión profunda.

Objetivo de 3 clases (fondo / interior / borde) y post-proceso h-maxima + watershed (post.py).
Modos:
  --modo hpo     4 trials de Optuna (TPE, semilla 0, MedianPruner), ≤ 15 min de GPU cada uno, objetivo AP en val.
  --modo final   semillas con la mejor configuración; --variante selecciona la ablación (un factor a la vez):
                 base | sin_borde | sin_aug | loss_ce.  La variante base también produce la ablación «sin h-maxima»
                 (mismo modelo, marcadores = componentes conexas), porque no requiere reentrenar.
  --prueba       2 imágenes por split, 1 época corta (verificación).
"""
from __future__ import annotations
import argparse, json, os, time
os.environ.setdefault("KERAS_BACKEND", "torch")
import numpy as np
import common as C
import post

BASE = "unetpp"
DEFAULT = dict(lr=1e-3, f=16, w_borde=3.0, crop=256, bs=8)   # f=32 no cabe en 6 GB con Keras+torch (7 GB, desborda a RAM)
VARIANTES = {"base": {}, "sin_borde": {"n_clases": 2}, "sin_aug": {"aug": False}, "loss_ce": {"dice": False}}
STEPS = 100            # pasos por época (lotes de recortes aleatorios)
PESOS = C.RAIZ / "salidas" / "seg_pesos"


# ----------------------------------------------------------------------------- modelo
def build(nc, f=32, depth=4):
    import keras
    from keras import layers

    def block(x, filt, name):
        for k in range(2):
            x = layers.Conv2D(filt, 3, padding="same", use_bias=False, name=f"{name}_c{k}")(x)
            x = layers.BatchNormalization(name=f"{name}_bn{k}")(x)
            x = layers.Activation("relu", name=f"{name}_r{k}")(x)
        return x

    inp = keras.Input((None, None, 1))
    F = [f * 2 ** i for i in range(depth + 1)]
    X = {}
    for i in range(depth + 1):
        X[(i, 0)] = block(inp if i == 0 else layers.MaxPooling2D(name=f"p{i}")(X[(i - 1, 0)]), F[i], f"x{i}0")
    for j in range(1, depth + 1):
        for i in range(depth + 1 - j):
            up = layers.UpSampling2D(interpolation="bilinear", name=f"u{i}{j}")(X[(i + 1, j - 1)])
            X[(i, j)] = block(layers.Concatenate(name=f"cat{i}{j}")([*(X[(i, k)] for k in range(j)), up]), F[i], f"x{i}{j}")
    outs = [layers.Conv2D(nc, 1, activation="softmax", dtype="float32", name=f"out{j}")(X[(0, j)]) for j in range(1, depth + 1)]
    return keras.Model(inp, outs, name="unetpp")


def make_loss(weights, dice=True):
    from keras import ops
    w = np.asarray(weights, np.float32)

    def loss(y_true, y_pred):
        y_pred = ops.clip(y_pred, 1e-6, 1.0 - 1e-6)
        wt = ops.convert_to_tensor(w, dtype=y_pred.dtype)
        ce = ops.mean(-ops.sum(y_true * ops.log(y_pred) * wt, axis=-1))
        if not dice:
            return ce
        inter = ops.sum(y_true * y_pred, axis=(0, 1, 2)); den = ops.sum(y_true + y_pred, axis=(0, 1, 2))
        return ce + 1.0 - ops.mean((2.0 * inter + 1.0) / (den + 1.0))
    return loss


# ----------------------------------------------------------------------------- datos
def norm(x):
    x = x.astype(np.float32)
    return (x - x.mean()) / (x.std() + 1e-6)


def pad16(x):
    H, W = x.shape[:2]
    ph, pw = (-H) % 16, (-W) % 16
    return np.pad(x, ((0, ph), (0, pw)) + ((0, 0),) * (x.ndim - 2), mode="reflect"), (H, W)


def make_datasets(Xtr, Ttr, Xva, Tva, cfg, seed, n_out, steps):
    import keras
    nc = cfg["n_clases"]

    class Crops(keras.utils.PyDataset):
        def __init__(self):
            super().__init__(workers=1, use_multiprocessing=False)
            self.epoch = 0

        def __len__(self):
            return steps

        def on_epoch_end(self):
            self.epoch += 1

        def __getitem__(self, idx):
            rng = np.random.default_rng([seed, self.epoch, idx])
            c, bs = cfg["crop"], cfg["bs"]
            xb = np.empty((bs, c, c, 1), np.float32); yb = np.empty((bs, c, c, nc), np.float32)
            for b in range(bs):
                k = rng.integers(len(Xtr)); H, W = Xtr[k].shape
                r0, c0 = rng.integers(0, H - c + 1), rng.integers(0, W - c + 1)
                x = norm(Xtr[k, r0:r0 + c, c0:c0 + c]); t = Ttr[k, r0:r0 + c, c0:c0 + c]
                if cfg["aug"]:
                    rot = rng.integers(4); x, t = np.rot90(x, rot), np.rot90(t, rot)
                    if rng.random() < 0.5:
                        x, t = x[:, ::-1], t[:, ::-1]
                    x = x * rng.uniform(0.8, 1.2) + rng.uniform(-0.2, 0.2)          # contraste / brillo
                    if rng.random() < 0.3:
                        x = x + rng.normal(0, 0.05, x.shape)                          # ruido
                xb[b, ..., 0] = x; yb[b] = np.eye(nc, dtype=np.float32)[t]
            return xb, tuple([yb] * n_out)

    class Full(keras.utils.PyDataset):
        def __init__(self):
            super().__init__(workers=1, use_multiprocessing=False)

        def __len__(self):
            return int(np.ceil(len(Xva) / 2))

        def __getitem__(self, idx):
            xs, ys = [], []
            for k in range(idx * 2, min(idx * 2 + 2, len(Xva))):
                x, _ = pad16(norm(Xva[k])[..., None]); t, _ = pad16(Tva[k])
                xs.append(x); ys.append(np.eye(nc, dtype=np.float32)[t])
            yb = np.stack(ys)
            return np.stack(xs), tuple([yb] * n_out)

    return Crops(), Full()


def predict(model, X, bs=2):
    out = []
    for k in range(0, len(X), bs):
        xb, shapes = zip(*(pad16(norm(x)[..., None]) for x in X[k:k + bs]))
        H, W = shapes[0]
        ps = model.predict_on_batch(np.stack(xb))
        ps = [np.asarray(p.detach().cpu() if hasattr(p, "detach") else p) for p in ps]
        p = np.mean(ps, axis=0)[:, :H, :W]                                              # media de las 4 cabezas
        out.extend(p.astype(np.float16))
    return np.stack(out)


# ----------------------------------------------------------------------------- entrenamiento
def train(cfg, seed, data, max_min, max_epochs, steps, trial=None, log=print):
    import keras, torch
    keras.utils.set_random_seed(seed)
    keras.mixed_precision.set_dtype_policy("mixed_bfloat16")
    Xtr, Ttr, Xva, Tva = data
    nc = cfg["n_clases"]
    model = build(nc, cfg["f"])
    w = [1.0, 1.0, cfg["w_borde"]][:nc] if nc == 3 else [1.0, 1.0]
    model.compile(optimizer=keras.optimizers.AdamW(cfg["lr"], weight_decay=1e-4),
                  loss=[make_loss(w, cfg["dice"])] * 4, loss_weights=[0.25] * 4)
    tr, va = make_datasets(Xtr, Ttr, Xva, Tva, cfg, seed, 4, steps)
    t0 = time.time()

    class Budget(keras.callbacks.Callback):
        pruned = False

        def on_epoch_end(self, epoch, logs=None):
            log(f"    época {epoch + 1}: loss={logs['loss']:.4f} val_loss={logs['val_loss']:.4f} ({(time.time() - t0) / 60:.1f} min)")
            if trial is not None:
                trial.report(logs["val_loss"], epoch)
                if trial.should_prune():
                    Budget.pruned = True; self.model.stop_training = True
            if time.time() - t0 > max_min * 60:
                log(f"    tope de tiempo ({max_min} min) alcanzado"); self.model.stop_training = True

    torch.cuda.reset_peak_memory_stats()
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    h = model.fit(tr, validation_data=va, epochs=max_epochs, callbacks=[Budget(), es], verbose=0)
    info = {"seg_entreno": time.time() - t0, "epocas": len(h.history["loss"]),
            "curvas": {k: [float(v) for v in vals] for k, vals in h.history.items() if k in ("loss", "val_loss")},
            "vram_pico_gb": C.vram_peak_gb(), "n_parametros": int(model.count_params()), "podado": Budget.pruned}
    return model, info


def load_data(n=None, nc=3):
    tf = post.targets_3class if nc == 3 else post.targets_2class
    _, Xtr, Ytr = C.load_split("train", n)
    _, Xva, Yva = C.load_split("val", n)
    Ttr = np.stack([tf(y) for y in Ytr]); Tva = np.stack([tf(y) for y in Yva])
    return (Xtr, Ttr, Xva, Tva), Yva


def full_cfg(extra=None):
    cfg = {**DEFAULT, "n_clases": 3, "aug": True, "dice": True}
    cfg.update(C.best_config(BASE) or {})
    cfg.update(extra or {})
    return cfg


# ----------------------------------------------------------------------------- modos
def run_hpo(a, log):
    import optuna
    d = C.OUT / (("_prueba_" if a.prueba else "") + BASE) / "hpo"; d.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name=BASE, storage=f"sqlite:///{(d / 'optuna.db').as_posix()}", load_if_exists=True,
                                direction="maximize", sampler=optuna.samplers.TPESampler(seed=0),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=1, n_warmup_steps=3))
    data, Yva = load_data(a.n)
    hechos = [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]
    for t in study.trials:                               # trials interrumpidos (corte de luz, etc.) se repiten
        if t.state == optuna.trial.TrialState.RUNNING:
            log(f"  trial {t.number} quedó a medias; se ignora")

    def objective(trial):
        cfg = {"n_clases": 3, "aug": True, "dice": True,
               "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True), "f": 16,
               "w_borde": trial.suggest_categorical("w_borde", [1.0, 3.0, 5.0]), "crop": trial.suggest_categorical("crop", [256, 384]),
               "bs": 8}
        if cfg["crop"] == 384:
            cfg["bs"] = 4
        log(f"Trial {trial.number}: {cfg}")
        model, info = train(cfg, 0, data, a.max_min, a.epochs, a.steps, trial=trial, log=log)
        pv = predict(model, data[2])
        ap = C.quick_ap(Yva, [post.to_instances(p.astype(np.float32)) for p in pv])
        log(f"Trial {trial.number}: AP_val={ap:.4f} épocas={info['epocas']} {info['seg_entreno'] / 60:.1f} min podado={info['podado']}")
        trial.set_user_attr("info", {k: v for k, v in info.items() if k != "curvas"}); trial.set_user_attr("curvas", info["curvas"])
        del model
        import gc, torch; gc.collect(); torch.cuda.empty_cache()
        if info["podado"]:
            raise optuna.TrialPruned()
        return ap

    restantes = a.trials - len(hechos)
    if restantes > 0:
        study.optimize(objective, n_trials=restantes, catch=(RuntimeError,))
    ok = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = max(ok, key=lambda t: t.value)
    cfg = dict(best.params); cfg["f"] = 16; cfg["bs"] = 4 if cfg["crop"] == 384 else 8
    (d / "best.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    (d / "trials.json").write_text(json.dumps([{"numero": t.number, "estado": t.state.name, "params": t.params, "ap_val": t.value,
                                                **t.user_attrs} for t in study.trials], indent=1), encoding="utf-8")
    log(f"Mejor configuración: {cfg} AP_val={best.value:.4f}")


def run_final(a, log):
    var = VARIANTES[a.variante]
    name = BASE if a.variante == "base" else f"{BASE}_abl_{a.variante}"
    if a.prueba:
        name = "_prueba_" + name
    cfg = full_cfg(var)
    if C.best_config(BASE) is None:
        log("AVISO: no hay best.json de HPO; se usa la configuración por defecto")
    data, Yva = load_data(a.n, cfg["n_clases"])
    I_te, Xte, _ = C.load_split("test", a.n)
    for seed in a.seeds:
        if not a.prueba and C.is_done(name, seed) and (a.variante != "base" or C.is_done(f"{BASE}_abl_sin_hmax", seed)):
            log(f"{name} s{seed} ya está hecho; se salta"); continue
        log(f"=== {name} semilla {seed} cfg={cfg}")
        model, info = train(cfg, seed, data, a.max_min, a.epochs, a.steps, log=log)
        PESOS.mkdir(parents=True, exist_ok=True)
        model.save_weights(str(PESOS / f"{name}_s{seed}.weights.h5"))
        pv = predict(model, data[2])
        t0 = time.time(); pt = predict(model, Xte); t_pred = time.time() - t0
        variantes_pp = [(name, True)] + ([(("_prueba_" if a.prueba else "") + f"{BASE}_abl_sin_hmax", False)] if a.variante == "base" else [])
        for run_name, hmax in variantes_pp:
            grid = post.default_grid(hmax)
            best_pp, ap_val, res = post.tune(list(pv), list(Yva), grid)
            log(f"  {run_name}: post-proceso {best_pp} AP_val={ap_val:.4f}")
            d = C.run_dir(run_name, seed)
            t0 = time.time()
            for i, p in zip(I_te, pt):
                C.save_pred(d, i, post.to_instances(p.astype(np.float32), **best_pp))
            t_pp = time.time() - t0
            info_run = {"modelo": run_name, "semilla": seed, "hiperparametros": cfg, "post_proceso": best_pp, "ap_val": ap_val,
                        "rejilla_post": [{"cfg": c, "ap_val": v} for c, v in res], **info,
                        "seg_inferencia_por_imagen": (t_pred + t_pp) / len(I_te), "pesos": str(PESOS / f"{name}_s{seed}.weights.h5")}
            if a.prueba:
                log(f"  prueba OK: {len(I_te)} predicciones guardadas en {d}"); continue
            probs = {i: 1.0 - p[..., 0].astype(np.float32) for i, p in zip(I_te, pt)}
            df = C.evaluate_run(d, probs)
            C.write_run(d, info_run)
            log(f"  {run_name} s{seed}: AP_test={df.ap.mean():.4f}")
        del model
        import gc, torch; gc.collect(); torch.cuda.empty_cache()
    if not a.prueba:
        C.summarize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modo", choices=["hpo", "final"], default="final")
    p.add_argument("--variante", choices=list(VARIANTES), default="base")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--max-min", type=float, default=None, help="tope de seguridad en minutos de entrenamiento por modelo")
    p.add_argument("--epochs", type=int, default=None, help="tope de épocas (100 pasos; ~0.9 min/época sin competencia)")
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--prueba", action="store_true")
    a = p.parse_args()
    # El presupuesto se fija en épocas (robusto a pausas o a otros procesos en la GPU); el tope en minutos es de seguridad.
    # HPO: 15 épocas ≈ 14 min de GPU por trial (≤ 15 min preregistrados). Final: hasta 60 épocas con paciencia 5.
    if a.epochs is None:
        a.epochs = 15 if a.modo == "hpo" else 60
    if a.max_min is None:
        a.max_min = 25.0 if a.modo == "hpo" else 90.0
    if a.prueba:
        a.n, a.epochs, a.steps, a.seeds, a.trials = 2, 1, 3, [0], 1
    log = C.Log(C.OUT / BASE / f"log_{a.modo}_{a.variante}{'_prueba' if a.prueba else ''}.txt")
    log(f"Inicio {vars(a)}")
    C.build_cache()
    if a.modo == "hpo":
        if a.prueba:
            a.n = 2
        run_hpo(a, log)
    else:
        run_final(a, log)


if __name__ == "__main__":
    main()
