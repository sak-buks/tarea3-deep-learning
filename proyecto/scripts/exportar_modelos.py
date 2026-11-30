"""Exporta los artefactos que sirve la API a proyecto/models/ (no versionado en Git; se registra su hash).

- texto.joblib: mejor modelo ligero de texto (NB-SVM por defecto; `python exportar_modelos.py lr` para TF-IDF + LR) con los
  hiperparámetros de su HPO (outputs/nlp/<modelo>_resumen.json), reentrenado con train+val y semilla 0.
- cellpose_cyto2_ft_s0: pesos fine-tuned (salidas/seg_pesos/models) + post-proceso elegido en validación (run.json).
"""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
import joblib, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from nlp_ligeros import cargar, tfidf_lr  # noqa: E402

MD = ROOT / "models"; MD.mkdir(exist_ok=True)


NOMBRE_TEXTO = {"lr": "TF-IDF + regresión logística", "nbsvm": "NB-SVM (TF-IDF binario + LR con razón NB)"}


def texto(modelo="nbsvm"):
    """Reentrena con train+val y semilla 0 el modelo ligero elegido, con los hiperparámetros de su HPO."""
    from tarea3.modelos_texto import NBSVM
    df, cls = cargar(); r = json.loads((ROOT / f"outputs/nlp/{modelo}_resumen.json").read_text(encoding="utf-8"))
    trva = df[df.split != "test"]; te = df[df.split == "test"]
    pipe = (NBSVM(r["best"], 0) if modelo == "nbsvm" else tfidf_lr(r["best"], 0)).fit(trva.x.values, trva.y.values)
    from sklearn.metrics import f1_score
    f1 = f1_score(te.y.values, pipe.predict(te.x.values), average="macro")
    for viejo in ("texto_lr.joblib", "texto_lr.json"):
        (MD / viejo).unlink(missing_ok=True)
    joblib.dump(pipe, MD / "texto.joblib")
    json.dump({"version": f"{modelo}-1.0", "clases": [str(c) for c in cls], "hiperparametros": r["best"],
               "info": {"modelo": NOMBRE_TEXTO[modelo], "f1_macro_test_s0": round(float(f1), 4),
                        "f1_macro_val_hpo": round(float(r["f1_val"]), 4), "datos": "outputs/nlp_dedup.parquet (train+val)"}},
              open(MD / "texto.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(modelo, "F1 test s0 =", round(f1, 4))


def imagen():
    rj = json.loads((ROOT / "outputs/seg/cellpose_cyto2_ft/s0/run.json").read_text(encoding="utf-8"))
    src = ROOT.parent / "salidas/seg_pesos/models/cellpose_cyto2_ft_s0"; shutil.copy2(src, MD / src.name)
    met = pd.read_csv(ROOT / "outputs/seg/cellpose_cyto2_ft/s0/metrics_test.csv")
    json.dump({"version": "cellpose-cyto2-ft-s0", "archivo": src.name, "diametro": rj["hiperparametros"]["diam_labels"],
               "niter": rj["hiperparametros"]["niter"], **rj["post_proceso"],
               "info": {"modelo": "Cellpose cyto2 fine-tuned", "ap_test_s0": round(float(met.ap.mean()), 4),
                        "ap_val": round(float(rj["ap_val"]), 4)}},
              open(MD / "cellpose.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("imagen AP test s0 =", round(float(met.ap.mean()), 4))


if __name__ == "__main__":
    texto(sys.argv[1] if len(sys.argv) > 1 else "nbsvm"); imagen()
