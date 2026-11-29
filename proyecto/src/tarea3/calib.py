"""Calibración (ECE, Brier, temperature scaling) y deriva (PSI, KS, MMD)."""
from __future__ import annotations
import numpy as np
from scipy import stats


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def expected_calibration_error(probs, y, n_bins: int = 15) -> float:
    probs, y = np.asarray(probs), np.asarray(y)
    conf, acc = probs.max(1), (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def binary_ece(p, y, n_bins: int = 15) -> float:
    p = np.asarray(p, float).ravel(); y = np.asarray(y).ravel()
    return expected_calibration_error(np.stack([1 - p, p], 1), y.astype(int), n_bins)


def brier(probs, y) -> float:
    probs = np.asarray(probs); Y = np.eye(probs.shape[1])[np.asarray(y)]
    return float(((probs - Y) ** 2).sum(1).mean())


def fit_temperature(logits, y) -> float:
    """Temperature scaling (Guo et al., 2017): minimiza la NLL en validación."""
    from scipy.optimize import minimize_scalar
    logits, y = np.asarray(logits), np.asarray(y)

    def nll(T):
        p = softmax(logits / T)
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)


def psi(ref, cur, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index con cortes por cuantiles de la referencia."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), eps, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def mmd_rbf(X, Y, gamma: float | None = None) -> float:
    """MMD² insesgado con kernel RBF (mediana heurística si gamma es None)."""
    X, Y = np.atleast_2d(X), np.atleast_2d(Y)
    Z = np.vstack([X, Y]); d2 = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    if gamma is None:
        gamma = 1.0 / max(np.median(d2[d2 > 0]), 1e-12)
    K = np.exp(-gamma * d2); n, m = len(X), len(Y)
    kxx, kyy, kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())


def drift_report(ref, cur) -> dict:
    ks = stats.ks_2samp(ref, cur)
    return dict(psi=psi(ref, cur), ks_stat=float(ks.statistic), ks_p=float(ks.pvalue))
