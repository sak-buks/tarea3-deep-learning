"""Particiones sin fuga: agrupadas por muestra (imágenes) y deduplicadas (texto)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def grouped_train_val_test(df: pd.DataFrame, group: str, strat: str, seed: int = 42, n_splits: int = 7):
    """~70/15/15 agrupado y estratificado: 1/7 test, 1/7 val, 5/7 train (≈71/14/14)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.empty(len(df), int)
    for k, (_, te) in enumerate(sgkf.split(df, df[strat], df[group])):
        folds[te] = k
    split = np.where(folds == 0, "test", np.where(folds == 1, "val", "train"))
    out = df.copy(); out["split"] = split
    assert not set(out.loc[out.split == "test", group]) & set(out.loc[out.split != "test", group])
    assert not set(out.loc[out.split == "val", group]) & set(out.loc[out.split == "train", group])
    return out


def minhash_near_duplicates(texts, threshold: float = 0.8, num_perm: int = 128, shingle: int = 5):
    """Pares casi duplicados por MinHash/LSH sobre shingles de palabras."""
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm); mh = []
    for i, t in enumerate(texts):
        w = str(t).lower().split(); m = MinHash(num_perm=num_perm)
        for s in {" ".join(w[j:j + shingle]) for j in range(max(len(w) - shingle + 1, 1))}:
            m.update(s.encode("utf8"))
        mh.append(m); lsh.insert(str(i), m)
    pares = set()
    for i, m in enumerate(mh):
        for j in lsh.query(m):
            j = int(j)
            if j > i:
                pares.add((i, j))
    return sorted(pares)
