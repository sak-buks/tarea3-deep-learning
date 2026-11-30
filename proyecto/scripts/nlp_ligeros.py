"""Modelos ligeros de NLP: baselines, TF-IDF+LR, NB-SVM, TF-IDF+XGBoost, FastText, Word2Vec+BiLSTM, CNN-1D.

Protocolo (pre-registro): HPO con Optuna TPE (semilla 0, 20 trials) sobre validación; los modelos TF-IDF y FastText
además con validación anidada 5x3 sobre train+val para estimar varianza; 5 semillas por modelo final; test sellado una vez.
Salidas: outputs/nlp/<modelo>_pred_test.parquet (probabilidades por documento y semilla) y resúmenes JSON.
Uso: python scripts/nlp_ligeros.py --modelos lr nbsvm xgb fasttext bilstm cnn --trials 20
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("KERAS_BACKEND", "torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tarea3.config import set_global_seed
from tarea3 import data_text as dt
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "outputs" / "nlp"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]


def cargar(prepro="estandar"):
    df = pd.read_parquet(ROOT / "outputs" / "nlp_dedup.parquet")
    stop = ENGLISH_STOP_WORDS if prepro != "minimo" else None
    df["x"] = [dt.clean(t, prepro, stop) for t in df.text]
    cls = np.array(sorted(df.Category.unique())); df["y"] = np.searchsorted(cls, df.Category)
    return df, cls


def f1m(y, p):
    return f1_score(y, p, average="macro")


# ---------------- modelos TF-IDF ----------------
def tfidf_lr(params, seed):
    from sklearn.pipeline import make_pipeline
    return make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=params["min_df"], ngram_range=(1, params["ngram"]),
                                         max_features=params["max_features"]),
                         LogisticRegression(C=params["C"], max_iter=4000, random_state=seed))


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


def xgb_model(params, seed):
    from sklearn.pipeline import make_pipeline
    from xgboost import XGBClassifier
    return make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=3, max_features=params["max_features"]),
                         XGBClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"], learning_rate=params["lr"],
                                       subsample=.8, colsample_bytree=params["colsample"], tree_method="hist", random_state=seed,
                                       n_jobs=4, eval_metric="mlogloss"))


class FastTextClf:
    def __init__(self, params, seed):
        self.p, self.seed = params, seed

    def fit(self, X, y):
        import fasttext, tempfile
        self.classes_ = np.unique(y)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            for t, k in zip(X, y):
                f.write(f"__label__{k} {t}\n")
        self.m = fasttext.train_supervised(f.name, lr=self.p["lr"], epoch=self.p["epoch"], wordNgrams=self.p["wordNgrams"],
                                           dim=self.p["dim"], minn=self.p["minn"], maxn=self.p["minn"] + 3 if self.p["minn"] else 0,
                                           seed=self.seed, thread=1, verbose=0)
        os.unlink(f.name); return self

    def predict_proba(self, X):
        P = np.zeros((len(X), len(self.classes_)))
        for i, t in enumerate(X):
            labs, ps = self.m.predict(t, k=len(self.classes_))
            for l, p in zip(labs, ps):
                P[i, np.searchsorted(self.classes_, int(l.replace("__label__", "")))] = p
        return P / P.sum(1, keepdims=True).clip(1e-12)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


ESPACIOS = {
    "lr": lambda t: dict(C=t.suggest_float("C", 0.1, 100, log=True), min_df=t.suggest_int("min_df", 1, 5),
                         ngram=t.suggest_int("ngram", 1, 2), max_features=t.suggest_categorical("max_features", [20000, 50000, None])),
    "nbsvm": lambda t: dict(C=t.suggest_float("C", 0.01, 10, log=True), min_df=t.suggest_int("min_df", 1, 5),
                            ngram=t.suggest_int("ngram", 1, 2), max_features=t.suggest_categorical("max_features", [20000, 50000])),
    "xgb": lambda t: dict(max_features=t.suggest_categorical("max_features", [5000, 10000]), n_estimators=t.suggest_int("n_estimators", 100, 400, step=100),
                          max_depth=t.suggest_int("max_depth", 3, 8), lr=t.suggest_float("lr", 0.03, 0.3, log=True),
                          colsample=t.suggest_float("colsample", 0.3, 1.0)),
    "fasttext": lambda t: dict(lr=t.suggest_float("lr", 0.05, 1.0, log=True), epoch=t.suggest_int("epoch", 5, 50),
                               wordNgrams=t.suggest_int("wordNgrams", 1, 3), dim=t.suggest_categorical("dim", [50, 100]),
                               minn=t.suggest_categorical("minn", [0, 3])),
}
CONSTRUCTOR = {"lr": tfidf_lr, "nbsvm": NBSVM, "xgb": xgb_model, "fasttext": FastTextClf}


def hpo(nombre, Xtr, ytr, Xva, yva, trials):
    def obj(t):
        p = ESPACIOS[nombre](t); m = CONSTRUCTOR[nombre](p, 0).fit(Xtr, ytr)
        return f1m(yva, m.predict(Xva))
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    st.optimize(obj, n_trials=trials)
    return st


def nested(nombre, X, y, trials_inner, k_out=5):
    """Validación anidada: HPO (trials_inner, sobre un split interno 80/20) dentro de cada fold externo."""
    sc = []
    for f, (a, b) in enumerate(StratifiedKFold(k_out, shuffle=True, random_state=1).split(X, y)):
        ia, ib = next(StratifiedKFold(5, shuffle=True, random_state=2).split(X[a], y[a]))
        st = hpo(nombre, X[a][ia], y[a][ia], X[a][ib], y[a][ib], trials_inner)
        m = CONSTRUCTOR[nombre](ESPACIOS[nombre](optuna.trial.FixedTrial(st.best_params)), 0).fit(X[a], y[a])
        sc.append(f1m(y[b], m.predict(X[b])))
    return sc


def correr_tfidf(nombre, df, cls, trials, anidada):
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    t0 = time.time(); st = hpo(nombre, tr.x.values, tr.y.values, va.x.values, va.y.values, trials)
    best = ESPACIOS[nombre](optuna.trial.FixedTrial(st.best_params)); t_hpo = time.time() - t0
    imp = {}
    try:
        imp = optuna.importance.get_param_importances(st)
    except Exception:
        pass
    filas = []; tiempos = []
    trva = pd.concat([tr, va])
    for s in SEEDS:
        set_global_seed(s); t0 = time.time()
        m = CONSTRUCTOR[nombre](best, s).fit(trva.x.values, trva.y.values); tiempos.append(time.time() - t0)
        P = m.predict_proba(te.x.values)
        filas.append(pd.DataFrame(P, columns=cls).assign(seed=s, ID=te.ID.values, y=te.y.values))
        # predicciones de validación (modelo entrenado solo con train) para calibración y umbrales
        mv = CONSTRUCTOR[nombre](best, s).fit(tr.x.values, tr.y.values)
        pd.DataFrame(mv.predict_proba(va.x.values), columns=cls).assign(seed=s, ID=va.ID.values, y=va.y.values) \
            .to_parquet(OUT / f"{nombre}_pred_val_s{s}.parquet")
    pd.concat(filas).to_parquet(OUT / f"{nombre}_pred_test.parquet")
    res = dict(modelo=nombre, best=st.best_params, f1_val=st.best_value, t_hpo_s=t_hpo, t_fit_s=float(np.mean(tiempos)), importancia=imp)
    if anidada:
        X, y = trva.x.values, trva.y.values; t0 = time.time()
        res["anidada_f1_folds"] = nested(nombre, X, y, trials_inner=max(trials // 2, 5)); res["t_anidada_s"] = time.time() - t0
    json.dump(res, open(OUT / f"{nombre}_resumen.json", "w"), indent=1, default=float)
    print(nombre, {k: v for k, v in res.items() if k not in ("importancia",)}, flush=True)


def baselines(df, cls):
    from sklearn.dummy import DummyClassifier
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    m = DummyClassifier(strategy="most_frequent").fit(pd.concat([tr, va]).x, pd.concat([tr, va]).y)
    P = m.predict_proba(te.x); full = np.zeros((len(te), len(cls))); full[:, m.classes_] = P
    pd.DataFrame(full, columns=cls).assign(seed=0, ID=te.ID.values, y=te.y.values).to_parquet(OUT / "mayoritaria_pred_test.parquet")


# ---------------- Keras: Word2Vec + BiLSTM y CNN-1D ----------------
def secuencias(df, seq_len, vocab=None, max_vocab=30000):
    toks = [t.split() for t in df.x]
    if vocab is None:
        from collections import Counter
        c = Counter(w for t in toks for w in t)
        vocab = {w: i + 2 for i, (w, _) in enumerate(c.most_common(max_vocab))}     # 0 = padding, 1 = <UNK>
    X = np.zeros((len(toks), seq_len), np.int64)
    for i, t in enumerate(toks):
        ids = [vocab.get(w, 1) for w in t[:seq_len]]; X[i, :len(ids)] = ids
    return X, vocab


def w2v_matrix(df_train, vocab, dim, sg, seed):
    from gensim.models import Word2Vec
    m = Word2Vec([t.split() for t in df_train.x], vector_size=dim, window=5, min_count=1, sg=sg, seed=seed, workers=1, epochs=10)
    E = np.random.default_rng(seed).normal(0, .1, (len(vocab) + 2, dim)).astype("float32"); E[0] = 0
    cubiertas = 0
    for w, i in vocab.items():
        if w in m.wv:
            E[i] = m.wv[w]; cubiertas += 1
    return E, cubiertas / len(vocab)


def AtencionEnmascarada():
    """Pooling por atención aditiva simple con la máscara de padding aplicada explícitamente (la versión con
    layers.Softmax fallaba en Keras 3 porque la máscara (B, T) no se difunde a los puntajes (B, T, 1))."""
    import keras
    from keras import layers, ops

    class _Atencion(layers.Layer):
        def __init__(self, **kw):
            super().__init__(**kw); self.supports_masking = True

        def build(self, shape):
            self.w = layers.Dense(1); self.w.build(shape)

        def call(self, x, mask=None):
            s = ops.squeeze(self.w(x), -1)
            if mask is not None:
                s = ops.where(mask, s, ops.full_like(s, -1e9))
            a = ops.softmax(s, axis=1)
            return ops.sum(ops.expand_dims(a, -1) * x, axis=1)

        def compute_mask(self, x, mask=None):
            return None

    return _Atencion()


def keras_model(tipo, p, n_cls, E):
    import keras
    from keras import layers
    inp = keras.Input((p["sequence_length"],), dtype="int64")
    x = layers.Embedding(E.shape[0], E.shape[1], weights=[E], trainable=p.get("trainable", True), mask_zero=(tipo == "bilstm"))(inp)
    if tipo == "bilstm":
        for l in range(p["num_lstm_layers"]):
            last = l == p["num_lstm_layers"] - 1
            x = layers.Bidirectional(layers.LSTM(p["lstm_units"], return_sequences=not last or p["pooling"] != "ultimo"))(x)
        if p["pooling"] == "max":
            x = layers.GlobalMaxPooling1D()(x)
        elif p["pooling"] == "atencion":
            x = AtencionEnmascarada()(x)   # softmax sobre posiciones válidas (respeta la máscara de padding)
    else:
        x = layers.concatenate([layers.GlobalMaxPooling1D()(layers.Conv1D(p["filters"], k, activation="relu")(x)) for k in (2, 3, 4, 5)])
    x = layers.Dropout(p["dropout_rate"])(x)
    out = layers.Dense(n_cls, activation="softmax")(x)
    m = keras.Model(inp, out); m.compile(keras.optimizers.Adam(p["learning_rate"]), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def espacio_keras(tipo, t):
    p = dict(learning_rate=t.suggest_categorical("learning_rate", [0.0005, 0.001, 0.003]), batch_size=t.suggest_categorical("batch_size", [32, 64]),
             sequence_length=t.suggest_categorical("sequence_length", [50, 100]), max_epochs=t.suggest_categorical("max_epochs", [20, 50]),
             embedding_dim=t.suggest_categorical("embedding_dim", [100, 200]), dropout_rate=t.suggest_categorical("dropout_rate", [0.3, 0.5]),
             sg=t.suggest_categorical("sg", [0, 1]))
    if tipo == "bilstm":
        p.update(lstm_units=t.suggest_categorical("lstm_units", [32, 64, 128]), num_lstm_layers=t.suggest_categorical("num_lstm_layers", [1, 2]),
                 pooling=t.suggest_categorical("pooling", ["ultimo", "max", "atencion"]))
    else:
        p.update(filters=t.suggest_categorical("filters", [64, 128]))
    return p


def entrenar_keras(tipo, p, tr, va, n_cls, seed, trial=None):
    import keras
    set_global_seed(seed); keras.utils.set_random_seed(seed)
    Xtr, vocab = secuencias(tr, p["sequence_length"]); Xva, _ = secuencias(va, p["sequence_length"], vocab)
    E, cob = w2v_matrix(tr, vocab, p["embedding_dim"], p["sg"], seed)
    m = keras_model(tipo, p, n_cls, E)
    cbs = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_loss")]
    if trial is not None:
        class Poda(keras.callbacks.Callback):
            def on_epoch_end(self, ep, logs=None):
                trial.report(logs["val_accuracy"], ep)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        cbs.append(Poda())
    h = m.fit(Xtr, tr.y.values, validation_data=(Xva, va.y.values), epochs=p["max_epochs"], batch_size=p["batch_size"], verbose=0, callbacks=cbs)
    return m, vocab, cob, h


def correr_keras(tipo, df, cls, trials):
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    def obj(t):
        p = espacio_keras(tipo, t); m, vocab, _, _ = entrenar_keras(tipo, p, tr, va, len(cls), 0, t)
        Xva, _ = secuencias(va, p["sequence_length"], vocab)
        return f1m(va.y.values, m.predict(Xva, verbose=0).argmax(1))
    t0 = time.time()
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0), pruner=optuna.pruners.MedianPruner(n_warmup_steps=3))
    st.optimize(obj, n_trials=trials); t_hpo = time.time() - t0
    best = espacio_keras(tipo, optuna.trial.FixedTrial(st.best_params))
    try:
        imp = optuna.importance.get_param_importances(st)
    except Exception:
        imp = {}
    st.trials_dataframe().to_csv(OUT / f"{tipo}_hpo_trials.csv", index=False)
    filas, filas_va, tiempos, curvas = [], [], [], {}
    for s in SEEDS:
        t0 = time.time(); m, vocab, cob, h = entrenar_keras(tipo, best, tr, va, len(cls), s); tiempos.append(time.time() - t0)
        Xte, _ = secuencias(te, best["sequence_length"], vocab); Xva, _ = secuencias(va, best["sequence_length"], vocab)
        filas.append(pd.DataFrame(m.predict(Xte, verbose=0), columns=cls).assign(seed=s, ID=te.ID.values, y=te.y.values))
        filas_va.append(pd.DataFrame(m.predict(Xva, verbose=0), columns=cls).assign(seed=s, ID=va.ID.values, y=va.y.values))
        curvas[s] = {k: [float(v) for v in vs] for k, vs in h.history.items()}
        if s == 0:
            m.save(OUT / f"{tipo}_s0.keras"); json.dump(vocab, open(OUT / f"{tipo}_vocab.json", "w"))
    pd.concat(filas).to_parquet(OUT / f"{tipo}_pred_test.parquet")
    for s, f in zip(SEEDS, filas_va):
        f.to_parquet(OUT / f"{tipo}_pred_val_s{s}.parquet")
    res = dict(modelo=tipo, best=st.best_params, f1_val=st.best_value, t_hpo_s=t_hpo, t_fit_s=float(np.mean(tiempos)), importancia=imp,
               cobertura_w2v=cob, curvas=curvas, n_params=int(m.count_params()))
    json.dump(res, open(OUT / f"{tipo}_resumen.json", "w"), indent=1, default=float)
    print(tipo, {k: v for k, v in res.items() if k not in ("importancia", "curvas")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--modelos", nargs="+", default=["base", "lr", "nbsvm", "fasttext", "xgb", "cnn", "bilstm"])
    ap.add_argument("--trials", type=int, default=20); ap.add_argument("--sin-anidada", action="store_true")
    a = ap.parse_args(); df, cls = cargar()
    for mdl in a.modelos:
        if mdl == "base":
            baselines(df, cls)
        elif mdl in CONSTRUCTOR:
            correr_tfidf(mdl, df, cls, a.trials, anidada=not a.sin_anidada and mdl != "xgb")
        else:
            correr_keras(mdl, df, cls, a.trials)
