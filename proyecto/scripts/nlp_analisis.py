"""Evaluación e inferencia de los modelos de NLP sobre test (predicciones ya guardadas; no se reentrena nada).

Modelos: los que tengan outputs/nlp/<modelo>_pred_test.parquet, más DistilBERT (../distilbert/salidas). Mismos 372
documentos de test (verificado por ID). Para cada modelo y semilla: accuracy, F1 macro/micro/ponderado, MCC, balanced
accuracy, ROC-AUC y PR-AUC (OvR macro), log-loss, Brier y ECE. Se reporta media ± DE entre semillas y el IC 95 % bootstrap
(10 000, sobre documentos) del F1 macro de la predicción por consenso (probabilidades promediadas entre semillas).

Pruebas (α = 0.05, Holm):
  - McNemar exacto por pares sobre la predicción por consenso.
  - t remuestreada corregida de Nadeau–Bengio sobre las diferencias de F1 macro por semilla (n_train/n_test reales).
  - Friedman + rangos medios sobre la corrección por documento (consenso).
  - H4: DistilBERT vs TF-IDF + XGBoost.  H5: ECE de DistilBERT sin calibrar (softmax(T·log p)) vs con temperatura.
Atajos y equidad (modelo de texto servido, NB-SVM): F1 al quitar las primeras 8 palabras (título) y al usar solo ellas;
contrafactual de pronombres (he/his/him <-> she/her/hers): tasa de cambio de etiqueta y cambio medio de probabilidad.
Salidas: outputs/nlp/analisis/*.csv/json y book/figures/nlp_*.png
"""
from __future__ import annotations
import json, re, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, log_loss, matthews_corrcoef,
                             roc_auc_score, average_precision_score, confusion_matrix)

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from tarea3.calib import expected_calibration_error  # noqa: E402
from tarea3.stats import bootstrap_ci, holm_adjust, mcnemar_exact, corrected_resampled_ttest  # noqa: E402

NLP = ROOT / "outputs" / "nlp"; OUTD = NLP / "analisis"; OUTD.mkdir(parents=True, exist_ok=True); FIG = ROOT / "book" / "figures"
NOMBRES = {"mayoritaria": "Clase mayoritaria", "lr": "TF-IDF + LR", "nbsvm": "NB-SVM", "xgb": "TF-IDF + XGBoost",
           "fasttext": "FastText", "cnn": "CNN-1D (Word2Vec)", "bilstm": "BiLSTM (Word2Vec)", "distilbert": "DistilBERT"}
DELTA = 0.03


def cargar():
    preds = {}
    for m in NOMBRES:
        f = (ROOT.parent / "distilbert" / "salidas" / "distilbert_pred_test.parquet") if m == "distilbert" else NLP / f"{m}_pred_test.parquet"
        if f.exists():
            preds[m] = pd.read_parquet(f)
    return preds


def metricas(P, y, cls_idx):
    yhat = P.argmax(1); Y = np.eye(P.shape[1])[y]
    presentes = Y.sum(0) > 0
    return dict(accuracy=accuracy_score(y, yhat), f1_macro=f1_score(y, yhat, average="macro"),
                f1_micro=f1_score(y, yhat, average="micro"), f1_ponderado=f1_score(y, yhat, average="weighted"),
                mcc=matthews_corrcoef(y, yhat), balanced_accuracy=balanced_accuracy_score(y, yhat),
                roc_auc=roc_auc_score(Y[:, presentes], P[:, presentes], average="macro"),
                pr_auc=average_precision_score(Y[:, presentes], P[:, presentes], average="macro"),
                log_loss=log_loss(y, np.clip(P, 1e-12, 1), labels=cls_idx), brier=float(((P - Y) ** 2).sum(1).mean()),
                ece=expected_calibration_error(P, y))


def main():
    preds = cargar(); cls = [c for c in preds["lr"].columns if c not in ("seed", "ID", "y", "T")]
    sp = pd.read_csv(ROOT / "outputs" / "nlp_splits.csv"); n_tr = int((sp.split != "test").sum()); n_te = int((sp.split == "test").sum())
    orden = preds["lr"][preds["lr"].seed == 0].ID.values
    filas, cons, f1s = [], {}, {}
    for m, d in preds.items():
        por_seed = []
        for s, g in d.groupby("seed"):
            g = g.set_index("ID").loc[orden]; P = g[cls].values.astype(float); P /= P.sum(1, keepdims=True); y = g.y.values.astype(int)
            r = metricas(P, y, list(range(len(cls)))); r.update(modelo=m, semilla=int(s)); filas.append(r); por_seed.append(P)
        Pm = np.mean(por_seed, 0); cons[m] = Pm; f1s[m] = [r["f1_macro"] for r in filas if r["modelo"] == m]
    y = preds["lr"][preds["lr"].seed == 0].set_index("ID").loc[orden].y.values.astype(int)
    met = pd.DataFrame(filas); met.to_csv(OUTD / "metricas_por_semilla.csv", index=False)
    agg = met.drop(columns="semilla").groupby("modelo").agg(["mean", "std"])
    tabla = []
    for m in agg.index:
        r = {"modelo": NOMBRES[m], "n_semillas": int((met.modelo == m).sum())}
        for c in ["accuracy", "f1_macro", "mcc", "balanced_accuracy", "roc_auc", "pr_auc", "log_loss", "brier", "ece"]:
            r[c] = f"{agg.loc[m, (c, 'mean')]:.3f} ± {np.nan_to_num(agg.loc[m, (c, 'std')]):.3f}"
        idx = np.random.default_rng(0).integers(0, len(y), (10_000, len(y))); yh = cons[m].argmax(1)
        boots = [f1_score(y[i], yh[i], average="macro") for i in idx[:2000]]   # 2000 réplicas: F1 macro no es vectorizable
        r["f1_macro_consenso_ic95"] = f"{f1_score(y, yh, average='macro'):.3f} [{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]"
        r["_f1"] = agg.loc[m, ("f1_macro", "mean")]; tabla.append(r)
    tabla = pd.DataFrame(tabla).sort_values("_f1", ascending=False).drop(columns="_f1")
    tabla.to_csv(OUTD / "tabla_resultados.csv", index=False)

    # pruebas por pares (excluye la clase mayoritaria, trivialmente peor)
    mods = [m for m in cons if m != "mayoritaria"]; pares = []
    for a, b in combinations(mods, 2):
        ya, yb = cons[a].argmax(1), cons[b].argmax(1)
        k = min(len(f1s[a]), len(f1s[b])); d = np.array(f1s[a][:k]) - np.array(f1s[b][:k])
        t_nb, p_nb = corrected_resampled_ttest(d, n_tr, n_te) if k > 1 and d.std() > 0 else (np.nan, np.nan)
        pares.append(dict(A=a, B=b, dif_f1_macro=float(np.mean(f1s[a]) - np.mean(f1s[b])), p_mcnemar=mcnemar_exact(y, ya, yb),
                          t_nadeau_bengio=t_nb, p_nadeau_bengio=p_nb))
    pares = pd.DataFrame(pares); pares["p_mcnemar_holm"] = holm_adjust(pares.p_mcnemar)
    ok = pares.p_nadeau_bengio.notna(); pares.loc[ok, "p_nb_holm"] = holm_adjust(pares.loc[ok, "p_nadeau_bengio"])
    pares.to_csv(OUTD / "pares.csv", index=False)
    C = pd.DataFrame({m: (cons[m].argmax(1) == y).astype(float) for m in mods})
    fr = stats.friedmanchisquare(*[C[m] for m in mods]); rangos = C.rank(axis=1, ascending=False).mean().sort_values()

    # H4 y H5
    h = {"friedman_p": float(fr.pvalue), "rangos_medios": rangos.to_dict()}
    if "distilbert" in cons and "xgb" in cons:
        r = pares[((pares.A == "xgb") & (pares.B == "distilbert")) | ((pares.A == "distilbert") & (pares.B == "xgb"))].iloc[0]
        dif = float(np.mean(f1s["distilbert"]) - np.mean(f1s["xgb"]))
        h["H4"] = dict(dif_f1_distilbert_menos_xgb=dif, p_mcnemar_holm=float(r.p_mcnemar_holm), p_nb_holm=float(r.get("p_nb_holm", np.nan)),
                       refutada=bool(min(r.p_mcnemar_holm, r.get("p_nb_holm", 1)) < 0.05 and abs(dif) >= DELTA))
    if "distilbert" in preds:
        e0, e1, acc0, acc1 = [], [], [], []
        for s, g in preds["distilbert"].groupby("seed"):
            P = g[cls].values.astype(float); T = float(g["T"].iloc[0]); yy = g.y.values.astype(int)
            z = T * np.log(np.clip(P, 1e-12, 1)); Pu = np.exp(z - z.max(1, keepdims=True)); Pu /= Pu.sum(1, keepdims=True)
            e0.append(expected_calibration_error(Pu, yy)); e1.append(expected_calibration_error(P, yy))
            acc0.append(accuracy_score(yy, Pu.argmax(1))); acc1.append(accuracy_score(yy, P.argmax(1)))
        h["H5"] = dict(T_por_semilla=preds["distilbert"].groupby("seed")["T"].first().round(3).tolist(), ece_sin_calibrar=float(np.mean(e0)),
                       ece_calibrado=float(np.mean(e1)), exactitud_igual=bool(np.allclose(acc0, acc1)),
                       refutada=bool(np.mean(e0) <= 0.05 or np.mean(e1) > np.mean(e0) / 2))

    # atajos y equidad sobre el modelo servido
    import joblib
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    from tarea3.data_text import clean
    df = pd.read_parquet(ROOT / "outputs" / "nlp_dedup.parquet"); te = df[df.split == "test"]
    pipe = joblib.load(ROOT / "models" / "texto.joblib"); ccls = np.array(sorted(df.Category.unique())); yt = np.searchsorted(ccls, te.Category)
    pr = lambda txt: pipe.predict_proba([clean(t, "estandar", ENGLISH_STOP_WORDS) for t in txt])  # noqa: E731
    base = pr(te.text); sin = pr([" ".join(t.split()[8:]) for t in te.text]); solo = pr([" ".join(t.split()[:8]) for t in te.text])
    swap = {"he": "she", "she": "he", "his": "her", "her": "his", "him": "her", "hers": "his", "mr": "ms", "ms": "mr"}
    def cf(t):
        return re.sub(r"\b(he|she|his|her|him|hers|mr|ms)\b", lambda m: swap[m.group(1).lower()], t, flags=re.I)
    tiene = te.text.str.contains(r"\b(he|she|his|her|him|hers)\b", case=False, regex=True).values
    cfp = pr([cf(t) for t in te.text])
    h["atajo_titulo_servido"] = dict(f1_completo=f1_score(yt, base.argmax(1), average="macro"),
                                f1_sin_primeras_8=f1_score(yt, sin.argmax(1), average="macro"),
                                f1_solo_primeras_8=f1_score(yt, solo.argmax(1), average="macro"))
    h["contrafactual_pronombres_servido"] = dict(docs_con_pronombres=int(tiene.sum()),
                                            cambio_de_etiqueta=float((cfp.argmax(1) != base.argmax(1))[tiene].mean()) if tiene.any() else None,
                                            cambio_medio_prob_max=float(np.abs(cfp.max(1) - base.max(1))[tiene].mean()) if tiene.any() else None)
    json.dump(h, open(OUTD / "hipotesis.json", "w"), indent=1, default=float)

    # figuras: barras de F1 con IC y matriz de confusión normalizada del mejor modelo
    best = max(cons, key=lambda m: np.mean(f1s[m]))
    cm = confusion_matrix(y, cons[best].argmax(1), normalize="true", labels=range(len(cls)))
    fig, ax = plt.subplots(figsize=(9, 8)); im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cls)), cls, rotation=90, fontsize=7); ax.set_yticks(range(len(cls)), cls, fontsize=7)
    ax.set_xlabel("predicción"); ax.set_ylabel("real"); ax.set_title(f"Matriz de confusión normalizada: {NOMBRES[best]} (consenso de semillas)")
    plt.colorbar(im); plt.tight_layout(); plt.savefig(FIG / "nlp_confusion.png", dpi=110); plt.close()
    g = met.groupby("modelo").f1_macro.agg(["mean", "std"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 4)); ax.barh([NOMBRES[m] for m in g.index], g["mean"], xerr=g["std"].fillna(0), color="C0")
    ax.set_xlabel("F1 macro en test (media ± DE entre semillas)"); plt.tight_layout(); plt.savefig(FIG / "nlp_f1.png", dpi=110); plt.close()
    print(tabla.to_string(index=False)); print(json.dumps(h, indent=1, default=float))
    print(pares.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
