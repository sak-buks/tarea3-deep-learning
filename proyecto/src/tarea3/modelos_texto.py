"""Modelos de texto servibles sin dependencias de entrenamiento (copia exacta de NB-SVM de scripts/nlp_ligeros.py,
para que el artefacto serializado se pueda cargar en el contenedor sin optuna ni keras)."""
from __future__ import annotations
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class NBSVM:
    """NB-SVM (Wang & Manning, 2012): regresión logística sobre features escaladas por la razón log de Naive Bayes, uno-vs-resto."""
    def __init__(self, params, seed):
        self.p, self.seed = params, seed

    def fit(self, X, y):
        self.vec = TfidfVectorizer(binary=True, use_idf=False, norm=None, min_df=self.p["min_df"], ngram_range=(1, self.p["ngram"]),
                                   max_features=self.p["max_features"])
        B = self.vec.fit_transform(X); self.classes_ = np.unique(y); self.r, self.m = [], []
        for k in self.classes_:
            pk = B[y == k].sum(0) + 1; qk = B[y != k].sum(0) + 1
            r = np.asarray(np.log((pk / pk.sum()) / (qk / qk.sum()))).ravel(); self.r.append(r)
            self.m.append(LogisticRegression(C=self.p["C"], max_iter=3000, random_state=self.seed).fit(B.multiply(r).tocsr(), (y == k).astype(int)))
        return self

    def decision(self, X):
        B = self.vec.transform(X)
        return np.stack([m.decision_function(B.multiply(r).tocsr()) for m, r in zip(self.m, self.r)], 1)

    def predict_proba(self, X):
        from scipy.special import softmax
        return softmax(self.decision(X), 1)

    def predict(self, X):
        return self.classes_[self.decision(X).argmax(1)]
