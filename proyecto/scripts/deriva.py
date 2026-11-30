"""Experimento de deriva simulada (RQ8), texto e imagen.

Monitor: test se divide al azar en dos mitades disjuntas: «referencia» (periodo sin deriva) y «flujo». Las ventanas de
N ejemplos se muestrean (con reemplazo) de la mitad «flujo» y se les inyecta deriva de intensidad alfa. No se usa
validación como referencia porque el modelo de texto servido se entrenó con train+val (su confianza ahí está inflada). Puntaje del detector = máximo, sobre las señales, del estadístico KS entre referencia y
ventana (señales de covariables y de predicción). Umbral = percentil 95 del puntaje bajo ausencia de deriva (alfa = 0),
calibrado con ventanas independientes de las que se usan para medir la tasa de falsas alarmas.

  texto : modelo servido (modelo de texto servido (NB-SVM)). Derivas: «vocabulario» (fracción alfa de palabras reemplazadas por tokens fuera
          del vocabulario) y «longitud» (se conserva solo la fracción 1 - alfa inicial del documento).
          Señales: n.º de palabras, tasa OOV respecto al train, confianza máxima y entropía de la predicción.
  imagen: U-Net++ s0 con su post-proceso. Deriva: desenfoque gaussiano sigma = 3·alfa y ruido gaussiano sd = 25·alfa.
          Señales: var. del Laplaciano, DE de intensidad, fracción de píxeles de célula y n.º de instancias predichas.

Se reporta: AUC del detector vs alfa, tasa de falsas alarmas empírica, retardo de detección en un flujo gradual
(alfa crece linealmente desde la ventana 5) y caída de la métrica de la tarea (F1 macro / AP) vs alfa.
Salidas: outputs/deriva/*.csv, *.json y book/figures/deriva_*.png
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("KERAS_BACKEND", "torch")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "seg")]
OUT = ROOT / "outputs" / "deriva"; OUT.mkdir(parents=True, exist_ok=True); FIG = ROOT / "book" / "figures"
ALFAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]; N_WIN = 30; N_REP = 200


def puntaje(ref: dict, cur: dict) -> float:
    return max(stats.ks_2samp(ref[k], cur[k]).statistic for k in ref)


def monitor(senales_por_alfa, nombre, rng):
    """senales_por_alfa[alfa] = dict señal -> array por ejemplo de test (misma longitud)."""
    n = len(next(iter(senales_por_alfa[0.0].values())))
    perm = np.random.default_rng(123).permutation(n); i_ref, i_flujo = perm[: n // 2], perm[n // 2:]
    ref = {k: v[i_ref] for k, v in senales_por_alfa[0.0].items()}
    def ventana(a):
        idx = rng.choice(i_flujo, N_WIN); return {k: v[idx] for k, v in senales_por_alfa[a].items()}
    nulo_cal = np.array([puntaje(ref, ventana(0.0)) for _ in range(N_REP)]); thr = float(np.quantile(nulo_cal, 0.95))
    nulo = np.array([puntaje(ref, ventana(0.0)) for _ in range(N_REP)])
    filas = []
    for a in ALFAS[1:]:
        s = np.array([puntaje(ref, ventana(a)) for _ in range(N_REP)])
        filas.append(dict(deriva=nombre, alfa=a, auc=roc_auc_score(np.r_[np.zeros(N_REP), np.ones(N_REP)], np.r_[nulo, s]),
                          poder=float((s > thr).mean())))
    far = float((nulo > thr).mean())
    # flujo gradual: 5 ventanas sin deriva y luego alfa creciente (interpolando entre los niveles simulados)
    retardos = []
    for _ in range(50):
        for w in range(40):
            a = 0.0 if w < 5 else min(1.0, (w - 4) / 35)
            al = min(ALFAS, key=lambda x: abs(x - a))
            if puntaje(ref, ventana(al)) > thr and w >= 5:
                retardos.append(w - 5); break
        else:
            retardos.append(np.nan)
    return pd.DataFrame(filas), dict(deriva=nombre, umbral=thr, falsas_alarmas=far, retardo_mediano=float(np.nanmedian(retardos)),
                                     retardo_p90=float(np.nanpercentile(retardos, 90)))


# ----------------------------------------------------------------------------- texto
def texto(rng):
    import joblib
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    from tarea3.data_text import clean
    df = pd.read_parquet(ROOT / "outputs" / "nlp_dedup.parquet")
    pipe = joblib.load(ROOT / "models" / "texto.joblib"); cls = np.array(sorted(df.Category.unique()))
    df["x"] = [clean(t, "estandar", ENGLISH_STOP_WORDS) for t in df.text]; y = np.searchsorted(cls, df.Category)
    voc = set(w for t in df.x[df.split == "train"] for w in t.split())
    def senales(xs):
        P = pipe.predict_proba(xs)
        return dict(n_pal=np.array([len(t.split()) for t in xs], float),
                    oov=np.array([np.mean([w not in voc for w in t.split()]) if t.split() else 0 for t in xs]),
                    conf=P.max(1), ent=-(P * np.log(P + 1e-12)).sum(1)), P.argmax(1)
    def deriva(t, tipo, a, r):
        w = t.split()
        if tipo == "longitud":
            return " ".join(w[:max(1, int(round(len(w) * (1 - a))))]) if a < 1 else " ".join(w[:5])
        return " ".join(f"zq{r.integers(1e6)}" if r.random() < a else x for x in w)
    te = df[df.split == "test"]; yt = y[df.split == "test"]
    curvas, res, metr = [], [], []
    for tipo in ("vocabulario", "longitud"):
        por_alfa = {}
        for a in ALFAS:
            r = np.random.default_rng(1); xs = [deriva(t, tipo, a, r) for t in te.x] if a > 0 else te.x.tolist()
            por_alfa[a], pred = senales(xs)
            metr.append(dict(dominio="texto", deriva=tipo, alfa=a, metrica="f1_macro", valor=f1_score(yt, pred, average="macro")))
        c, rs = monitor(por_alfa, f"texto_{tipo}", rng); curvas.append(c); res.append(rs)
    return pd.concat(curvas), res, metr


# ----------------------------------------------------------------------------- imagen
def imagen(rng):
    from scipy import ndimage as ndi
    import common as C, post
    from m07_extras import load_unetpp
    import m02_unetpp as U
    from tarea3.metrics_seg import sartorius_score
    m, cfg, pp, _ = load_unetpp(0)
    def senales(X):
        P = U.predict(m, X); out = dict(lap=[], de=[], fg=[], n=[]); lbls = []
        for x, p in zip(X, P):
            lbl = post.to_instances(p.astype(np.float32), **pp); lbls.append(lbl)
            out["lap"].append(ndi.laplace(x.astype(float)).var()); out["de"].append(x.std())
            out["fg"].append(float((1 - p[..., 0] > .5).mean())); out["n"].append(float(lbl.max()))
        return {k: np.array(v) for k, v in out.items()}, lbls
    def deriva(x, tipo, a, r):
        x = x.astype(np.float32)
        y = ndi.gaussian_filter(x, 3 * a) if tipo == "desenfoque" else x + r.normal(0, 25 * a, x.shape)
        return np.clip(y, 0, 255).astype(np.uint8)
    _, Xt, Yt = C.load_split("test")
    curvas, res, metr = [], [], []
    for tipo in ("desenfoque", "ruido"):
        por_alfa = {}
        for a in ALFAS:
            r = np.random.default_rng(1); X = [deriva(x, tipo, a, r) for x in Xt] if a > 0 else Xt
            por_alfa[a], lbls = senales(X)
            metr.append(dict(dominio="imagen", deriva=tipo, alfa=a, metrica="ap",
                             valor=float(np.mean([sartorius_score(g, p) for g, p in zip(Yt, lbls)]))))
            print(tipo, a, metr[-1]["valor"], flush=True)
        c, rs = monitor(por_alfa, f"imagen_{tipo}", rng); curvas.append(c); res.append(rs)
    return pd.concat(curvas), res, metr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dominios", nargs="+", default=["texto", "imagen"]); a = ap.parse_args()
    for d in a.dominios:
        rng = np.random.default_rng(0)
        c, rs, mt = (texto if d == "texto" else imagen)(rng)
        c.to_csv(OUT / f"{d}_detector.csv", index=False); pd.DataFrame(mt).to_csv(OUT / f"{d}_metrica.csv", index=False)
        json.dump(rs, open(OUT / f"{d}_resumen.json", "w"), indent=1)
        mt = pd.DataFrame(mt); fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for k, g in c.groupby("deriva"):
            ax[0].plot(g.alfa, g.auc, "o-", label=k)
        for k, g in mt.groupby("deriva"):
            ax[1].plot(g.alfa, g.valor, "o-", label=k)
        ax[0].set_xlabel("intensidad de deriva α"); ax[0].set_ylabel("AUC del detector (KS máx.)"); ax[0].legend()
        ax[1].set_xlabel("intensidad de deriva α"); ax[1].set_ylabel(mt.metrica.iloc[0]); ax[1].legend()
        fig.suptitle(f"Deriva simulada ({d}): detección y caída de la métrica"); plt.tight_layout()
        plt.savefig(FIG / f"deriva_{d}.png", dpi=110); plt.close()
        print(c.round(3).to_string(index=False)); print(json.dumps(rs, indent=1)); print(mt.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
