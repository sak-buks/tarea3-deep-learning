"""Inferencia estadística sobre los resultados de segmentación (test, ya evaluado; no se reentrena nada).

Unidad de análisis: imagen (87 de test). Para los modelos con 3 semillas se promedia la métrica por imagen sobre semillas
(la varianza entre semillas se reporta aparte). Salidas en outputs/seg/estadistica/:
  tabla_resultados.csv      media [IC 95 % bootstrap, 10 000] por modelo y métrica
  pares_ap.csv              Wilcoxon pareado + Holm, d de Cohen pareado y delta de Cliff (AP) entre los modelos principales
  friedman.json             Friedman, rangos medios y diferencia crítica (Nemenyi)
  cd_diagram.png            diagrama de diferencia crítica
  por_tipo.csv / h3.json    AP por tipo celular y orden de modelos (H3, paradoja de Simpson)
  h2.json                   saturación de métricas de píxel y Spearman entre rankings de píxel y de instancia (H2)
  mixto.txt                 modelo mixto AP ~ modelo + (1 | sample_id)
  ablaciones.csv            base vs cada ablación (Wilcoxon + Holm, efecto)
  semillas.csv              media ± DE entre semillas (AP de test por semilla)
  taxonomia.csv / .png      taxonomía de errores por modelo y tipo celular
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import common as C
from tarea3.stats import bootstrap_ci, compare_models, critical_difference, cliffs_delta, holm_adjust

OUTD = C.OUT / "estadistica"; OUTD.mkdir(exist_ok=True)
PRINCIPALES = {"otsu_watershed": "Otsu + watershed", "maskrcnn_swint": "Mask R-CNN Swin-T", "hovernet": "Hover-Net",
               "unetpp": "U-Net++ + watershed", "cellpose_cyto2_zeroshot": "Cellpose cyto2 (zero-shot)",
               "cellpose_cyto2_ft": "Cellpose cyto2 (fine-tuned)", "sam_vitb_auto": "SAM ViT-B (auto)",
               "sam_vitb_box_maskrcnn_swint": "SAM ViT-B (cajas Mask R-CNN)", "sam_vitb_box_gt_oraculo": "SAM ViT-B (cajas GT, oráculo)"}
ABLACIONES = ["unetpp_abl_sin_hmax", "unetpp_abl_sin_borde", "unetpp_abl_sin_aug", "unetpp_abl_loss_ce", "unetpp_tta"]
METRICAS = ["ap", "ap50", "ap75", "pq", "aji", "dice", "iou", "precision", "recall", "inst_f1", "hd95", "boundary_f1",
            "balanced_accuracy", "auc_roc", "auc_pr", "count_abs_err"]
ERRS = ["err_correcta", "err_omitida", "err_falsa", "err_fusionada", "err_dividida", "err_borde"]


def cargar():
    filas = []
    for f in sorted(C.OUT.glob("*/s*/metrics_test.csv")):
        d = pd.read_csv(f); d["modelo"] = f.parent.parent.name; d["semilla"] = int(f.parent.name[1:]); filas.append(d)
    df = pd.concat(filas, ignore_index=True)
    sp = pd.read_csv(C.PROY / "outputs" / "seg_splits.csv")[["id_imagen", "sample_id"]].rename(columns={"id_imagen": "image_id"})
    return df.merge(sp, on="image_id", how="left")


def por_imagen(df):
    num = [c for c in METRICAS + ERRS if c in df]
    return df.groupby(["modelo", "image_id", "cell_type", "sample_id"])[num].mean().reset_index()


def tabla(pi):
    filas = []
    for m, g in pi.groupby("modelo"):
        r = {"modelo": m, "n_semillas": None}
        for c in METRICAS:
            x = g[c].replace([np.inf, -np.inf], np.nan).dropna()
            if len(x) == 0:
                r[c] = "n/a"; continue
            est, lo, hi = bootstrap_ci(x.values)
            r[c] = f"{est:.3f} [{lo:.3f}, {hi:.3f}]"; r[c + "_media"] = est
        filas.append(r)
    return pd.DataFrame(filas)


def cd_diagram(ranks, cd, path):
    ranks = ranks.sort_values(); k = len(ranks)
    fig, ax = plt.subplots(figsize=(10, 0.45 * k + 1.5))
    ax.set_xlim(1, k); ax.set_ylim(0, k + 1); ax.invert_xaxis(); ax.get_yaxis().set_visible(False)
    for i, (m, r) in enumerate(ranks.items()):
        y = k - i; ax.plot([r, r], [y, k + 0.6], color="0.6", lw=0.6); ax.plot(r, y, "o", color="C0")
        ax.text(r, y - 0.35, f"{PRINCIPALES.get(m, m)} ({r:.2f})", ha="center", fontsize=8)
    ax.plot([1, 1 + cd], [k + 0.8, k + 0.8], color="k", lw=2); ax.text(1 + cd / 2, k + 0.9, f"CD = {cd:.2f}", ha="center")
    ax.set_xlabel("rango medio de AP por imagen (1 = mejor)"); ax.set_title("Diagrama de diferencia crítica (Friedman + Nemenyi)")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def main():
    df = cargar(); pi = por_imagen(df)
    t = tabla(pi); t["n_semillas"] = t.modelo.map(df.groupby("modelo").semilla.nunique())
    t.to_csv(OUTD / "tabla_resultados.csv", index=False)

    # varianza entre semillas (AP de test promedio por semilla)
    s = df.groupby(["modelo", "semilla"]).ap.mean().groupby("modelo").agg(["mean", "std", "count"])
    s.to_csv(OUTD / "semillas.csv")

    # comparación de los modelos principales (sin el oráculo, que usa información de la referencia)
    comp = [m for m in PRINCIPALES if m != "sam_vitb_box_gt_oraculo" and m in pi.modelo.unique()]
    W = pi[pi.modelo.isin(comp)].pivot(index="image_id", columns="modelo", values="ap")[comp].dropna()
    res = compare_models(W)
    res["pairwise"].to_csv(OUTD / "pares_ap.csv", index=False)
    cd = critical_difference(len(comp), len(W))
    json.dump({"friedman_stat": res["friedman_stat"], "friedman_p": res["friedman_p"], "n_imagenes": len(W),
               "rangos_medios": res["mean_ranks"].to_dict(), "cd_nemenyi": cd}, open(OUTD / "friedman.json", "w"), indent=1)
    cd_diagram(res["mean_ranks"], cd, C.PROY / "book" / "figures" / "seg_cd_diagram.png")

    # H3: ranking por tipo celular
    pt = pi[pi.modelo.isin(comp)].groupby(["cell_type", "modelo"]).ap.mean().unstack(0)
    pt.to_csv(OUTD / "por_tipo.csv")
    orden = {ct: list(pt[ct].sort_values(ascending=False).index) for ct in pt.columns}
    glob = list(W.mean().sort_values(ascending=False).index)
    rho = {ct: float(stats.spearmanr(pt.loc[glob, ct], range(len(glob), 0, -1)).statistic) for ct in pt.columns}
    json.dump({"orden_global": glob, "orden_por_tipo": orden, "identico_en_los_tres": all(o == glob for o in orden.values()),
               "spearman_con_global": rho, "mejor_por_tipo": {ct: o[0] for ct, o in orden.items()}},
              open(OUTD / "h3.json", "w"), indent=1)

    # H2: métricas de píxel vs instancia
    mm = pi[pi.modelo.isin(comp)].groupby("modelo")[["ap", "auc_roc", "balanced_accuracy", "dice"]].mean()
    h2 = {"medias": mm.round(4).to_dict()}
    for c in ["auc_roc", "balanced_accuracy", "dice"]:
        x = mm[[c, "ap"]].dropna()
        h2[f"spearman_ap_vs_{c}"] = float(stats.spearmanr(x["ap"], x[c]).statistic) if len(x) > 2 else None
        h2[f"n_modelos_{c}"] = int(len(x)); h2[f"satura_{c}_>0.95"] = bool((x[c] > 0.95).all()) if len(x) else None
    json.dump(h2, open(OUTD / "h2.json", "w"), indent=1)

    # modelo mixto: AP ~ modelo + (1 | sample_id)
    import statsmodels.formula.api as smf
    q = pi[pi.modelo.isin(comp)].copy(); q["modelo"] = pd.Categorical(q.modelo, categories=["unetpp"] + [m for m in comp if m != "unetpp"])
    try:
        fit = smf.mixedlm("ap ~ modelo", q, groups=q["sample_id"]).fit()
        open(OUTD / "mixto.txt", "w", encoding="utf-8").write(str(fit.summary()))
    except Exception as e:
        open(OUTD / "mixto.txt", "w", encoding="utf-8").write(f"no convergió: {e}")

    # ablaciones: base (unetpp) vs cada variante, pareado por imagen
    A = pi.pivot(index="image_id", columns="modelo", values="ap")
    filas = []
    for v in [a for a in ABLACIONES if a in A]:
        d = (A[v] - A["unetpp"]).dropna()
        p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
        est, lo, hi = bootstrap_ci(d.values)
        filas.append(dict(variante=v, diff_ap=est, ic_lo=lo, ic_hi=hi, cohen_dz=d.mean() / d.std(ddof=1),
                          cliffs_delta=cliffs_delta(A[v].dropna(), A["unetpp"].dropna()), p_raw=p))
    ab = pd.DataFrame(filas); ab["p_holm"] = holm_adjust(ab.p_raw); ab["reject"] = ab.p_holm < 0.05
    ab.to_csv(OUTD / "ablaciones.csv", index=False)

    # taxonomía de errores
    tx = pi[pi.modelo.isin(comp)].groupby(["modelo", "cell_type"])[ERRS].sum()
    tx.to_csv(OUTD / "taxonomia.csv")
    g = pi[pi.modelo.isin(comp)].groupby("modelo")[ERRS].sum(); g = g.div(g.sum(1), axis=0).loc[glob]
    ax = g.rename(index=PRINCIPALES).plot.barh(stacked=True, figsize=(10, 5), colormap="tab10")
    ax.set_xlabel("fracción de instancias (referencia + predichas)"); ax.set_title("Taxonomía de errores por modelo (test)")
    plt.tight_layout(); plt.savefig(C.PROY / "book" / "figures" / "seg_taxonomia.png", dpi=110); plt.close()

    print(t[["modelo", "n_semillas", "ap", "pq", "dice", "auc_roc"]].to_string(index=False))
    print("Friedman p =", res["friedman_p"], "| CD =", round(cd, 3)); print(ab.round(4).to_string(index=False))
    print(open(OUTD / "h3.json").read()[:800])


if __name__ == "__main__":
    main()
