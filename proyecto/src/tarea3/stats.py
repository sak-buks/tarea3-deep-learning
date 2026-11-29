"""Inferencia estadística: IC bootstrap, Friedman + Wilcoxon-Holm, efectos, Nadeau-Bengio, McNemar."""
from __future__ import annotations
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(x, stat=np.mean, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """IC bootstrap percentil sobre unidades de análisis. Devuelve (estimador, lo, hi)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = stat(x[idx], axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(x)), float(lo), float(hi)


def fmt_ci(x, nd: int = 3, **kw) -> str:
    m, lo, hi = bootstrap_ci(x, **kw)
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b)))


def holm_adjust(pvals) -> np.ndarray:
    p = np.asarray(pvals, float); m = len(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def compare_models(scores: pd.DataFrame, alpha: float = 0.05) -> dict:
    """scores: filas = unidades pareadas, columnas = modelos (>= 3). Friedman + Wilcoxon-Holm + efectos."""
    models = list(scores.columns)
    fr = stats.friedmanchisquare(*[scores[m] for m in models])
    rows = []
    for a, b in combinations(models, 2):
        d = scores[a] - scores[b]
        try:
            p = stats.wilcoxon(scores[a], scores[b]).pvalue
        except ValueError:
            p = 1.0
        sd = d.std(ddof=1)
        rows.append(dict(A=a, B=b, mean_diff=d.mean(), cohen_dz=(d.mean() / sd) if sd > 0 else 0.0,
                         cliffs_delta=cliffs_delta(scores[a], scores[b]), p_raw=p))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p_raw"]); out["reject"] = out["p_holm"] < alpha
    ranks = scores.rank(axis=1, ascending=False).mean().sort_values()
    return {"friedman_stat": float(fr.statistic), "friedman_p": float(fr.pvalue), "mean_ranks": ranks, "pairwise": out}


def critical_difference(k: int, n: int, alpha: float = 0.05) -> float:
    """Diferencia crítica de Nemenyi (Demšar, 2006) para k modelos y n unidades."""
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * n)))


def corrected_resampled_ttest(diffs, n_train: int, n_test: int):
    """t remuestreada corregida (Nadeau & Bengio, 2003)."""
    d = np.asarray(diffs, float); k = len(d)
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * d.var(ddof=1))
    return float(t), float(2 * stats.t.sf(abs(t), k - 1))


def mcnemar_exact(y_true, pred_a, pred_b) -> float:
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b01, b10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n = b01 + b10
    return 1.0 if n == 0 else float(stats.binomtest(b01, n, 0.5).pvalue)
