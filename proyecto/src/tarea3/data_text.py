"""Carga y utilidades de texto para Jarvis (hojas de vida, 24 categorías)."""
from __future__ import annotations
import os, re
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(os.environ.get("TAREA3_DATA", "data"))
CSV = DATA / "jarvis" / "Resume" / "Resume.csv"
TOKEN = re.compile(r"[a-z][a-z+#\.]*[a-z+#]|[a-z]")


def read_resumes() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    df["text"] = df.Resume_str.fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    return df


def tokens(t: str) -> list[str]:
    return TOKEN.findall(t.lower())


def clean(t: str, level: str = "estandar", stop=None) -> str:
    """Preprocesamiento por niveles: minimo (solo formato), estandar (minúsculas, símbolos, stopwords), agresivo (+números/URLs, lematización ligera)."""
    t = re.sub(r"\s+", " ", t).strip()
    if level == "minimo":
        return t
    t = t.lower()
    if level == "agresivo":
        t = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", t)
        t = re.sub(r"\d+", " ", t)
    t = re.sub(r"[^a-z0-9+#\s]", " ", t)
    w = t.split()
    if stop is not None:
        w = [x for x in w if x not in stop]
    if level == "agresivo":
        w = [re.sub(r"(ing|ed|es|s)$", "", x) if len(x) > 4 else x for x in w]
    return " ".join(w)


def head_tail(t: str, n_head: int, n_tail: int) -> str:
    w = t.split()
    return t if len(w) <= n_head + n_tail else " ".join(w[:n_head] + w[-n_tail:])


def mtld(words, thr: float = 0.72) -> float:
    """Measure of Textual Lexical Diversity (McCarthy & Jarvis, 2010), una pasada hacia adelante y otra hacia atrás."""
    def pasada(ws):
        fac = 0.0; seen = set(); n = 0
        for w in ws:
            n += 1; seen.add(w)
            if len(seen) / n <= thr:
                fac += 1; seen = set(); n = 0
        if n:
            fac += (1 - len(seen) / n) / (1 - thr)
        return len(ws) / fac if fac else float(len(ws))
    return (pasada(words) + pasada(words[::-1])) / 2 if words else 0.0


def flesch(t: str) -> float:
    sent = max(len(re.findall(r"[.!?]", t)), 1); w = re.findall(r"[A-Za-z]+", t)
    syl = sum(max(len(re.findall(r"[aeiouy]+", x.lower())), 1) for x in w)
    return 206.835 - 1.015 * len(w) / sent - 84.6 * syl / max(len(w), 1)


def log_odds_dirichlet(counts_a: pd.Series, counts_b: pd.Series, prior: pd.Series) -> pd.DataFrame:
    """Log-odds con prior informativo de Dirichlet (Monroe et al., 2008): z-score por palabra."""
    voc = prior.index
    ya, yb, a = counts_a.reindex(voc, fill_value=0), counts_b.reindex(voc, fill_value=0), prior
    na, nb, a0 = ya.sum(), yb.sum(), a.sum()
    d = np.log((ya + a) / (na + a0 - ya - a)) - np.log((yb + a) / (nb + a0 - yb - a))
    var = 1 / (ya + a) + 1 / (yb + a)
    return pd.DataFrame({"delta": d, "z": d / np.sqrt(var)}).sort_values("z", ascending=False)
