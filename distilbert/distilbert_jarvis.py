"""DistilBERT para Jarvis (24 categorías de hojas de vida). Tarea 3, sección 4.8.

Preregistro: truncamiento head+tail (128 primeros + 382 últimos tokens = 510 + [CLS]/[SEP]),
HPO de 4 trials sobre val, luego 5 semillas con la mejor configuración, temperature scaling en val.
Salidas en ./salidas/: distilbert_pred_test.parquet (prob. por clase, seed, ID, y),
distilbert_pred_val_s<k>.parquet, distilbert_resumen.json, log de tiempos y VRAM.

Uso:
  python distilbert_jarvis.py --prueba      # 2 min: modelo pequeño, verifica que todo corre
  python distilbert_jarvis.py               # corrida completa (reanuda si se corta)
"""
from __future__ import annotations
import argparse, json, time, platform
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

AQUI = Path(__file__).parent
OUT = AQUI / "salidas"; OUT.mkdir(exist_ok=True)
HEAD, TAIL = 128, 382
TRIALS = [  # 4 trials preregistrados: (lr, épocas)
    (2e-5, 4), (3e-5, 4), (5e-5, 3), (3e-5, 6)]
SEEDS = [0, 1, 2, 3, 4]


def log(msg):
    linea = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(linea, flush=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as f:
        f.write(linea + "\n")


def codificar(tok, textos, max_len):
    ids, att = [], []
    h, t = (HEAD, TAIL) if max_len == 512 else (max_len // 4, max_len - 2 - max_len // 4)
    for x in textos:
        w = tok(x, add_special_tokens=False, truncation=False)["input_ids"]
        if len(w) > h + t:
            w = w[:h] + w[-t:]
        w = [tok.cls_token_id] + w + [tok.sep_token_id]
        pad = max_len - len(w)
        ids.append(w + [tok.pad_token_id] * pad); att.append([1] * len(w) + [0] * pad)
    return torch.tensor(ids), torch.tensor(att)


def predecir(model, ids, att, bs, dev):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for i in range(0, len(ids), bs):
            out.append(model(input_ids=ids[i:i+bs].to(dev), attention_mask=att[i:i+bs].to(dev)).logits.float().cpu())
    return torch.cat(out).numpy()


def entrenar(nombre_modelo, n_cls, datos, lr, epocas, seed, a):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(nombre_modelo, num_labels=n_cls, ignore_mismatched_sizes=True).to(dev)
    (Xtr, Mtr, ytr), (Xva, Mva, yva) = datos
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(Xtr, Mtr, ytr), batch_size=a.bs, shuffle=True, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    pasos = epocas * len(dl) // a.accum
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * pasos), pasos)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    if dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
    mejor, mejor_estado, curva = -1, None, []
    t0 = time.time()
    for ep in range(epocas):
        model.train(); perd = 0
        for i, (x, m, y) in enumerate(dl):
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = model(input_ids=x.to(dev), attention_mask=m.to(dev), labels=y.to(dev)).loss / a.accum
            scaler.scale(loss).backward(); perd += loss.item() * a.accum
            if (i + 1) % a.accum == 0 or i + 1 == len(dl):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
        lv = predecir(model, Xva, Mva, a.bs * 2, dev)
        f1 = f1_score(yva.numpy(), lv.argmax(1), average="macro")
        curva.append({"epoca": ep + 1, "loss_train": perd / len(dl), "f1_val": f1})
        log(f"  lr={lr} seed={seed} época {ep+1}/{epocas} loss={perd/len(dl):.4f} F1_val={f1:.4f}")
        if f1 > mejor:  # early stopping por F1 macro en val
            mejor = f1; mejor_estado = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(mejor_estado)
    info = {"lr": lr, "epocas": epocas, "seed": seed, "f1_val": mejor, "curva": curva,
            "seg_entreno": time.time() - t0,
            "vram_pico_gb": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else None}
    return model, dev, info


def temperatura(logits, y):
    T = torch.ones(1, requires_grad=True)
    L, Y = torch.tensor(logits), torch.tensor(y)
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=200)
    def f():
        opt.zero_grad(); l = torch.nn.functional.cross_entropy(L / T.clamp(min=0.05), Y); l.backward(); return l
    opt.step(f)
    return float(T.clamp(min=0.05))


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prueba", action="store_true")
    p.add_argument("--modelo", default="distilbert-base-uncased")
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)  # lote efectivo 16
    a = p.parse_args()
    df = pd.read_parquet(AQUI / "nlp_dedup.parquet")
    cls = sorted(df.Category.unique()); m = {c: i for i, c in enumerate(cls)}
    df["y"] = df.Category.map(m)
    max_len, trials, seeds = 512, TRIALS, SEEDS
    if a.prueba:
        a.modelo = a.modelo if a.modelo != "distilbert-base-uncased" else "prajjwal1/bert-tiny"; max_len = 128; trials = [(5e-4, 1)]; seeds = [0]
        df = df.groupby("split").head(60)
    log(f"Inicio. modelo={a.modelo} GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NINGUNA'} prueba={a.prueba}")
    tok = AutoTokenizer.from_pretrained(a.modelo)
    S = {}
    for s in ("train", "val", "test"):
        d = df[df.split == s]
        ids, att = codificar(tok, d.text.tolist(), max_len)
        S[s] = (ids, att, torch.tensor(d.y.values), d.ID.values)
    datos = (S["train"][:3], S["val"][:3])
    sufijo = "_prueba" if a.prueba else ""
    f_hpo = OUT / f"hpo{sufijo}.json"
    hpo = json.loads(f_hpo.read_text()) if f_hpo.exists() else []
    for lr, ep in trials[len(hpo):]:  # reanuda
        log(f"HPO trial lr={lr} épocas={ep}")
        model, dev, info = entrenar(a.modelo, len(cls), datos, lr, ep, 0, a)
        hpo.append(info); f_hpo.write_text(json.dumps(hpo, indent=1))
        del model; torch.cuda.empty_cache()
    best = max(hpo, key=lambda r: r["f1_val"])
    log(f"Mejor HPO: lr={best['lr']} épocas={best['epocas']} F1_val={best['f1_val']:.4f}")
    filas, resumen = [], []
    for s in seeds:
        f_s = OUT / f"distilbert_pred_test_s{s}{sufijo}.parquet"
        if f_s.exists():
            filas.append(pd.read_parquet(f_s)); continue
        model, dev, info = entrenar(a.modelo, len(cls), datos, best["lr"], best["epocas"], s, a)
        lv = predecir(model, S["val"][0], S["val"][1], a.bs * 2, dev)
        t0 = time.time(); lt = predecir(model, S["test"][0], S["test"][1], a.bs * 2, dev)
        info["seg_inferencia_test"] = time.time() - t0
        T = temperatura(lv, S["val"][2].numpy()); info["T"] = T
        pv, pt = softmax(lv / T), softmax(lt / T)
        info["f1_test"] = f1_score(S["test"][2].numpy(), pt.argmax(1), average="macro")
        pd.DataFrame(pv, columns=cls).assign(seed=s, ID=S["val"][3], y=S["val"][2].numpy(), T=T) \
            .to_parquet(OUT / f"distilbert_pred_val_s{s}{sufijo}.parquet")
        d = pd.DataFrame(pt, columns=cls).assign(seed=s, ID=S["test"][3], y=S["test"][2].numpy(), T=T)
        d.to_parquet(f_s); filas.append(d)
        (OUT / f"distilbert_seed{s}{sufijo}.json").write_text(json.dumps(info, indent=1))
        log(f"Semilla {s}: F1_test={info['f1_test']:.4f} T={T:.3f} VRAM={info['vram_pico_gb']}")
        del model; torch.cuda.empty_cache()
    pd.concat(filas).to_parquet(OUT / f"distilbert_pred_test{sufijo}.parquet")
    for s in seeds:
        resumen.append(json.loads((OUT / f"distilbert_seed{s}{sufijo}.json").read_text()))
    (OUT / f"distilbert_resumen{sufijo}.json").write_text(json.dumps({
        "modelo": a.modelo, "head_tail": [HEAD, TAIL], "max_len": max_len, "hpo": hpo, "mejor": {k: best[k] for k in ("lr", "epocas")},
        "semillas": resumen, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version()}, indent=1))
    f1s = [r["f1_test"] for r in resumen]
    log(f"FIN. F1 macro test = {np.mean(f1s):.4f} ± {np.std(f1s):.4f} ({len(f1s)} semillas). Mándale a Ivan la carpeta 'salidas' en zip.")


if __name__ == "__main__":
    main()
