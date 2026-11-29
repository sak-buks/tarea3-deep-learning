"""Métricas de segmentación: píxel, borde, instancia, conteo y taxonomía de errores.

Todas operan sobre una imagen; la agregación se hace por imagen con IC bootstrap (stats.bootstrap_ci).
Supuesto: instancias disjuntas (mapa de etiquetas), por lo que con IoU > 0.5 el emparejamiento es único.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

THRESHOLDS = np.arange(0.5, 1.0, 0.05)


def dice_iou(pred, gt, eps: float = 1e-7):
    p, g = pred.astype(bool), gt.astype(bool)
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    return (2 * inter + eps) / (p.sum() + g.sum() + eps), (inter + eps) / (union + eps)


def pixel_confusion_metrics(pred, gt) -> dict:
    p, g = pred.astype(bool), gt.astype(bool)
    tp = np.logical_and(p, g).sum(); fp = np.logical_and(p, ~g).sum()
    fn = np.logical_and(~p, g).sum(); tn = np.logical_and(~p, ~g).sum()
    recall = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    return dict(precision=tp / max(tp + fp, 1), recall=recall, specificity=spec,
                balanced_accuracy=0.5 * (recall + spec), accuracy=(tp + tn) / max(p.size, 1))


def hausdorff95(a, b) -> float:
    """Distancia de Hausdorff al percentil 95 entre contornos (en píxeles)."""
    a, b = a.astype(bool), b.astype(bool)
    if not a.any() and not b.any():
        return 0.0
    if not a.any() or not b.any():
        return float("inf")
    sa, sb = a ^ ndi.binary_erosion(a), b ^ ndi.binary_erosion(b)
    da = ndi.distance_transform_edt(~sb)[sa]
    db = ndi.distance_transform_edt(~sa)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))


def boundary_f1(a, b, tol: int = 2) -> float:
    """F1 de borde con tolerancia de `tol` píxeles."""
    a, b = a.astype(bool), b.astype(bool)
    ca, cb = a ^ ndi.binary_erosion(a), b ^ ndi.binary_erosion(b)
    if not ca.any() and not cb.any():
        return 1.0
    if not ca.any() or not cb.any():
        return 0.0
    da, db = ndi.distance_transform_edt(~cb), ndi.distance_transform_edt(~ca)
    prec = (da[ca] <= tol).mean(); rec = (db[cb] <= tol).mean()
    return float(2 * prec * rec / max(prec + rec, 1e-12))


def _relabel(lbl):
    u, inv = np.unique(lbl, return_inverse=True)
    inv = inv.reshape(lbl.shape)
    return inv if u[0] == 0 else inv + 1


def instance_iou_matrix(gt_lbl, pr_lbl) -> np.ndarray:
    """Matriz IoU (n_gt x n_pred) entre mapas de etiquetas."""
    gt_lbl, pr_lbl = _relabel(gt_lbl), _relabel(pr_lbl)
    n_gt, n_pr = int(gt_lbl.max()), int(pr_lbl.max())
    idx = gt_lbl.ravel().astype(np.int64) * (n_pr + 1) + pr_lbl.ravel()
    inter = np.bincount(idx, minlength=(n_gt + 1) * (n_pr + 1)).reshape(n_gt + 1, n_pr + 1)
    a_gt, a_pr = inter.sum(1), inter.sum(0)
    union = a_gt[:, None] + a_pr[None, :] - inter
    return (inter / np.maximum(union, 1))[1:, 1:]


def sartorius_score(gt_lbl, pr_lbl, thresholds=THRESHOLDS) -> float:
    """Media sobre umbrales de IoU de TP/(TP+FP+FN) (métrica de la competencia; «AP@[.5:.95]»)."""
    iou = instance_iou_matrix(gt_lbl, pr_lbl)
    n_gt, n_pr = iou.shape
    scores = []
    for t in thresholds:
        tp = int((iou > t).sum()); fp = n_pr - tp; fn = n_gt - tp
        d = tp + fp + fn
        scores.append(tp / d if d else 1.0)
    return float(np.mean(scores))


def ap_at(gt_lbl, pr_lbl, t: float) -> float:
    return sartorius_score(gt_lbl, pr_lbl, thresholds=[t])


def panoptic_quality(gt_lbl, pr_lbl):
    """PQ = SQ * RQ (Kirillov et al., 2019). Devuelve (PQ, SQ, RQ)."""
    iou = instance_iou_matrix(gt_lbl, pr_lbl)
    n_gt, n_pr = iou.shape
    matched = iou > 0.5
    tp = int(matched.sum()); fp = n_pr - tp; fn = n_gt - tp
    if tp + fp + fn == 0:
        return 1.0, 1.0, 1.0
    sq = float(iou[matched].mean()) if tp else 0.0
    rq = tp / (tp + 0.5 * fp + 0.5 * fn)
    return sq * rq, sq, rq


def instance_prf(gt_lbl, pr_lbl, t: float = 0.5) -> dict:
    iou = instance_iou_matrix(gt_lbl, pr_lbl)
    n_gt, n_pr = iou.shape
    tp = int((iou > t).sum())
    p = tp / max(n_pr, 1); r = tp / max(n_gt, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-12))


def aji(gt_lbl, pr_lbl) -> float:
    """Aggregated Jaccard Index (Kumar et al., 2017)."""
    gt_lbl, pr_lbl = _relabel(gt_lbl), _relabel(pr_lbl)
    n_gt, n_pr = int(gt_lbl.max()), int(pr_lbl.max())
    if n_gt == 0:
        return 1.0 if n_pr == 0 else 0.0
    idx = gt_lbl.ravel().astype(np.int64) * (n_pr + 1) + pr_lbl.ravel()
    inter = np.bincount(idx, minlength=(n_gt + 1) * (n_pr + 1)).reshape(n_gt + 1, n_pr + 1)
    a_gt, a_pr = inter.sum(1)[1:], inter.sum(0)[1:]
    inter = inter[1:, 1:]
    union = a_gt[:, None] + a_pr[None, :] - inter
    used = np.zeros(n_pr, bool); C = U = 0
    for i in range(n_gt):
        if n_pr == 0:
            U += a_gt[i]; continue
        j = int(np.argmax(inter[i] / np.maximum(union[i], 1)))
        if inter[i, j] > 0:
            C += inter[i, j]; U += union[i, j]; used[j] = True
        else:
            U += a_gt[i]
    U += a_pr[~used].sum()
    return float(C / max(U, 1))


def error_taxonomy(gt_lbl, pr_lbl, t: float = 0.5, cover: float = 0.2) -> dict:
    """Clasifica errores de instancia: omitida, falsa, fusionada, dividida, borde impreciso.

    - fusionada: una predicción cubre (>= `cover` de su área) dos o más células de referencia.
    - dividida: una célula de referencia queda cubierta por dos o más predicciones.
    - borde impreciso / desplazada: el mejor par tiene 0.1 < IoU <= t.
    - omitida: célula sin predicción con IoU > 0.1; falsa: predicción sin referencia con IoU > 0.1.
    """
    gt_lbl, pr_lbl = _relabel(gt_lbl), _relabel(pr_lbl)
    n_gt, n_pr = int(gt_lbl.max()), int(pr_lbl.max())
    out = dict(correcta=0, omitida=0, falsa=0, fusionada=0, dividida=0, borde=0, n_gt=n_gt, n_pred=n_pr)
    if n_gt == 0 or n_pr == 0:
        out["omitida"], out["falsa"] = n_gt, n_pr
        return out
    idx = gt_lbl.ravel().astype(np.int64) * (n_pr + 1) + pr_lbl.ravel()
    inter = np.bincount(idx, minlength=(n_gt + 1) * (n_pr + 1)).reshape(n_gt + 1, n_pr + 1)
    a_gt, a_pr = inter.sum(1)[1:], inter.sum(0)[1:]
    inter = inter[1:, 1:]
    iou = inter / np.maximum(a_gt[:, None] + a_pr[None, :] - inter, 1)
    best_gt = iou.max(1); best_pr = iou.max(0)
    cov_pr = inter / np.maximum(a_pr[None, :], 1)      # fracción de la predicción j dentro de la célula i
    cov_gt = inter / np.maximum(a_gt[:, None], 1)      # fracción de la célula i dentro de la predicción j
    merged = (cov_pr >= cover).sum(0) >= 2
    split = (cov_gt >= cover).sum(1) >= 2
    out["correcta"] = int((best_gt > t).sum())
    out["fusionada"] = int(merged.sum())
    out["dividida"] = int((split & (best_gt <= t)).sum())
    out["borde"] = int(((best_gt > 0.1) & (best_gt <= t) & ~split).sum())
    out["omitida"] = int((best_gt <= 0.1).sum())
    out["falsa"] = int(((best_pr <= 0.1) & ~merged).sum())
    return out


def count_errors(gt_lbl, pr_lbl) -> int:
    return int(len(np.unique(pr_lbl)) - (0 in pr_lbl)) - int(len(np.unique(gt_lbl)) - (0 in gt_lbl))


def evaluate_image(gt_lbl, pr_lbl, prob=None) -> dict:
    """Todas las métricas de una imagen. `prob` (mapa de probabilidad de célula) es opcional."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    g, p = gt_lbl > 0, pr_lbl > 0
    d, j = dice_iou(p, g)
    pc = pixel_confusion_metrics(p, g)
    pq, sq, rq = panoptic_quality(gt_lbl, pr_lbl)
    ip = instance_prf(gt_lbl, pr_lbl)
    res = dict(ap=sartorius_score(gt_lbl, pr_lbl), ap50=ap_at(gt_lbl, pr_lbl, .5), ap75=ap_at(gt_lbl, pr_lbl, .75),
               pq=pq, sq=sq, rq=rq, aji=aji(gt_lbl, pr_lbl), inst_precision=ip["precision"], inst_recall=ip["recall"],
               inst_f1=ip["f1"], dice=d, iou=j, precision=pc["precision"], recall=pc["recall"],
               balanced_accuracy=pc["balanced_accuracy"], hd95=hausdorff95(p, g), boundary_f1=boundary_f1(p, g),
               count_gt=int(gt_lbl.max() > 0 and len(np.unique(gt_lbl)) - 1), count_pred=int(len(np.unique(pr_lbl)) - (0 in pr_lbl)))
    if prob is not None and g.any() and (~g).any():
        res["auc_roc"] = float(roc_auc_score(g.ravel(), prob.ravel()))
        res["auc_pr"] = float(average_precision_score(g.ravel(), prob.ravel()))
    res.update({f"err_{k}": v for k, v in error_taxonomy(gt_lbl, pr_lbl).items() if k not in ("n_gt", "n_pred")})
    return res
