import nbformat as nbf
nb=nbf.v4.new_notebook();C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s));code=lambda s:C.append(nbf.v4.new_code_cell(s))
md("""# 04. EDA y auditoría de datos de texto: Jarvis (clasificación de hojas de vida)

Contexto de reclutamiento: el análisis de atajos, PII y equidad es obligatorio.""")
code("""import os, sys, re, numpy as np, pandas as pd, matplotlib.pyplot as plt
from collections import Counter
sys.path.insert(0, '../src')
from tarea3 import data_text as dt
from tarea3.splits import minhash_near_duplicates
from tarea3.config import set_global_seed
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP
set_global_seed(42); FIG = '../book/figures'; OUT = '../outputs'
df = dt.read_resumes(); print(df.shape, df.columns.tolist())""")
md("## 1. Clases y longitud")
code("""vc = df.Category.value_counts(); print('razón de desbalance (máx/mín) =', round(vc.max() / vc.min(), 2))
df['n_pal'] = df.text.str.split().str.len()
fig, ax = plt.subplots(1, 2, figsize=(15, 4)); vc.plot.bar(ax=ax[0]); ax[0].set_title('documentos por categoría')
df.boxplot('n_pal', by='Category', ax=ax[1], rot=90); ax[1].set_title('palabras por documento'); plt.suptitle('')
plt.tight_layout(); plt.savefig(f'{FIG}/nlp_clases_longitud.png', dpi=100); plt.show()
print('percentiles de palabras:', df.n_pal.quantile([.5, .9, .95, .99]).to_dict())
print('documentos vacíos:', (df.n_pal == 0).sum())""")
code("""# Longitud en tokens del tokenizer real (WordPiece de DistilBERT) si está disponible; si no, se estima con 1.3 tokens/palabra
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    df['n_tok'] = [len(tok(t, add_special_tokens=True)['input_ids']) for t in df.text]
    fuente = 'tokenizer real'
except Exception as e:
    df['n_tok'] = (df.n_pal * 1.3).round().astype(int); fuente = f'estimación 1.3 tok/palabra (sin acceso al tokenizer: {type(e).__name__})'
print('tokens:', fuente, df.n_tok.quantile([.5, .9, .95, .99]).round().to_dict())
print('fracción truncada a 512 tokens:', (df.n_tok > 512).mean().round(3))
print(df.assign(trunc=df.n_tok > 512).groupby('Category').trunc.mean().sort_values().round(2).tail(5))""")
md("## 2. Frecuencias, n-gramas y vocabulario")
code("""toks = [dt.tokens(t) for t in df.text]
c_all = Counter(w for t in toks for w in t); c_ns = Counter(w for t in toks for w in t if w not in STOP)
print('top 20 con stopwords:', [w for w, _ in c_all.most_common(20)])
print('top 20 sin stopwords:', [w for w, _ in c_ns.most_common(20)])
from sklearn.feature_extraction.text import CountVectorizer
for n in (2, 3):
    cv = CountVectorizer(ngram_range=(n, n), stop_words='english', min_df=5); X = cv.fit_transform(df.text)
    voc = np.array(cv.get_feature_names_out())
    for cat in ['HR', 'CHEF', 'AVIATION']:
        s = np.asarray(X[(df.Category == cat).values].sum(0)).ravel(); print(f'{n}-gramas top {cat}:', list(voc[s.argsort()[::-1][:6]]))""")
code("""# Ley de Zipf y de Heaps
fr = np.array(sorted(c_all.values(), reverse=True)); rank = np.arange(1, len(fr) + 1)
pz = np.polyfit(np.log(rank[:5000]), np.log(fr[:5000]), 1)[0]
seen, V, N = set(), [], []
n = 0
for t in toks:
    for w in t:
        n += 1; seen.add(w)
    V.append(len(seen)); N.append(n)
ph = np.polyfit(np.log(N), np.log(V), 1)[0]
fig, ax = plt.subplots(1, 2, figsize=(11, 4)); ax[0].loglog(rank, fr); ax[0].set_title(f'Zipf: pendiente {pz:.2f}')
ax[1].loglog(N, V); ax[1].set_title(f'Heaps: V ~ N^{ph:.2f}'); plt.savefig(f'{FIG}/nlp_zipf_heaps.png', dpi=100); plt.show()""")
md("## 3. Auditoría de calidad")
code("""# 3.1 Duplicados exactos y casi duplicados (MinHash/LSH, Jaccard >= 0.8 en 5-gramas de palabras)
exact = df.text.duplicated(keep=False); print('documentos en grupos de duplicado exacto:', exact.sum())
pares = minhash_near_duplicates(df.text.tolist(), threshold=0.8)
print('pares casi duplicados:', len(pares), '| con etiqueta distinta:', sum(df.Category[a] != df.Category[b] for a, b in pares))
# eliminación: se conserva el primer documento de cada componente conexa
import networkx as nx
G = nx.Graph(); G.add_nodes_from(range(len(df))); G.add_edges_from(pares)
for _, idx in df[exact].groupby('text').groups.items():
    idx = list(idx); G.add_edges_from((idx[0], k) for k in idx[1:])
G.remove_nodes_from([i for i in df.index[df.n_pal == 0]])
keep = sorted(min(c) for c in nx.connected_components(G))
dd = df.loc[keep].reset_index(drop=True); print('documentos tras deduplicar y quitar vacíos:', len(dd), 'de', len(df))""")
code("""# Partición 70/15/15 estratificada (después de deduplicar)
from sklearn.model_selection import train_test_split
tr, te = train_test_split(dd.index, test_size=.15, stratify=dd.Category, random_state=42)
tr, va = train_test_split(tr, test_size=.15 / .85, stratify=dd.Category[tr], random_state=42)
dd['split'] = 'train'; dd.loc[va, 'split'] = 'val'; dd.loc[te, 'split'] = 'test'
dd[['ID', 'Category', 'split']].to_csv(f'{OUT}/nlp_splits.csv', index=False)
print(dd.split.value_counts().to_dict())
# verificación: ningún casi duplicado cruza particiones (ya eliminados) y OOV entre train y test
voc_tr = Counter(w for t in dd.text[dd.split == 'train'] for w in dt.tokens(t))
te_tok = [w for t in dd.text[dd.split == 'test'] for w in dt.tokens(t)]
print('tasa OOV en test (tokens):', round(np.mean([w not in voc_tr for w in te_tok]), 4))""")
code("""# 3.2 Atajo léxico: ¿el título del cargo al inicio del documento nombra la categoría?
def nombra_categoria(t, cat):
    head = ' '.join(t.split()[:8]).lower(); palabras = cat.lower().replace('-', ' ').split()
    # palabras de 2 letras (p. ej. 'hr') se buscan como palabra completa; las demás como subcadena
    return any(re.search(rf'{p}', head) if len(p) <= 2 else p in head for p in palabras)
dd['titulo_nombra_cat'] = [nombra_categoria(t, c) for t, c in zip(dd.text, dd.Category)]
print('fracción de documentos cuyas primeras 8 palabras contienen el nombre de su categoría:', dd.titulo_nombra_cat.mean().round(3))
print(dd.groupby('Category').titulo_nombra_cat.mean().sort_values().round(2).to_string())""")
code("""# 3.3 Palabras discriminativas: log-odds con prior de Dirichlet (Monroe et al., 2008), una categoría vs el resto
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(token_pattern=r'(?u)\\b[a-zA-Z][a-zA-Z]+\\b', min_df=3); Xc = cv.fit_transform(dd.text[dd.split == 'train'])
voc = cv.get_feature_names_out(); ytr = dd.Category[dd.split == 'train'].values
prior = pd.Series(np.asarray(Xc.sum(0)).ravel() * 0.01 + 0.01, index=voc)
for cat in ['HR', 'TEACHER', 'BPO', 'AUTOMOBILE']:
    a = pd.Series(np.asarray(Xc[ytr == cat].sum(0)).ravel(), index=voc); b = pd.Series(np.asarray(Xc[ytr != cat].sum(0)).ravel(), index=voc)
    lo = dt.log_odds_dirichlet(a, b, prior); print(f'{cat}:', ', '.join(f'{w} (z={z:.1f})' for w, z in lo.z.head(8).items()))""")
code("""# 3.4 Ruido de etiquetas: confident learning (Northcutt et al., 2021) con probabilidades fuera de muestra (TF-IDF + LR, 5-fold)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold
trn = dd[dd.split == 'train'].reset_index(drop=True)
pipe = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2)), LogisticRegression(C=10, max_iter=3000))
P = cross_val_predict(pipe, trn.text, trn.Category, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')
cls = np.unique(trn.Category); y = np.searchsorted(cls, trn.Category)
thr = np.array([P[y == k, k].mean() for k in range(len(cls))])           # umbral por clase (autoconfianza media)
sospechoso = (P[np.arange(len(y)), y] < thr[y]) & ((P >= thr).any(1)) & (P.argmax(1) != y)
print(f'etiquetas sospechosas (confident learning): {sospechoso.mean():.3f} del train ({sospechoso.sum()} docs)')
trn['sospechoso'] = sospechoso; trn['pred_cl'] = cls[P.argmax(1)]
print(trn[sospechoso].groupby(['Category', 'pred_cl']).size().sort_values(ascending=False).head(10))
trn.loc[sospechoso, ['ID', 'Category', 'pred_cl']].to_csv(f'{OUT}/nlp_sospechosos.csv', index=False)""")
code("""# 3.5 Estructura temática: LDA (BERTopic requiere embeddings preentrenados, no disponibles aquí) vs categorías
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics import adjusted_mutual_info_score
cvt = CountVectorizer(stop_words='english', min_df=5, max_df=.5); Xt = cvt.fit_transform(trn.text)
lda = LatentDirichletAllocation(24, random_state=0, learning_method='online').fit(Xt)
top = lda.transform(Xt).argmax(1); vt = cvt.get_feature_names_out()
print('AMI entre tópico dominante y categoría:', round(adjusted_mutual_info_score(trn.Category, top), 3))
for k in range(6): print(f'tópico {k}:', ' '.join(vt[lda.components_[k].argsort()[::-1][:8]]))""")
code("""# 3.6 PII y atributos protegidos o proxies
pat = {'email': r'\\S+@\\S+\\.\\w+', 'telefono': r'\\(?\\d{3}\\)?[ -.]?\\d{3}[ -.]\\d{4}', 'url': r'https?://|www\\.',
       'pronombre_fem': r'\\b(she|her|hers)\\b', 'pronombre_masc': r'\\b(he|him|his)\\b', 'edad': r'\\b(\\d{2}) years old\\b',
       'nacionalidad': r'\\b(citizen|citizenship|nationality|visa)\\b', 'redactado': r'\\b(company name|city|state)\\b'}
pii = pd.DataFrame({k: dd.text.str.lower().str.contains(v, regex=True) for k, v in pat.items()})
print((pii.mean() * 100).round(1).astype(str) + ' %')
print('Idioma: ASCII no imprimible por documento (mediana):', dd.text.map(lambda t: sum(ord(c) > 127 for c in t)).median())""")
code("""# 3.7 Diversidad léxica (TTR, MTLD) y legibilidad (Flesch) por clase: posibles atajos
dd['ttr'] = [len(set(dt.tokens(t))) / max(len(dt.tokens(t)), 1) for t in dd.text]
dd['mtld'] = [dt.mtld(dt.tokens(t)) for t in dd.text]; dd['flesch'] = dd.text.map(dt.flesch)
g = dd.groupby('Category')[['n_pal', 'ttr', 'mtld', 'flesch']].median().round(2); display(g)
from scipy.stats import kruskal
for c in ['n_pal', 'mtld', 'flesch']:
    print(c, 'Kruskal-Wallis p =', f"{kruskal(*[x[c].values for _, x in dd.groupby('Category')]).pvalue:.2e}")
dd.drop(columns=['Resume_html']).to_parquet(f'{OUT}/nlp_dedup.parquet')""")
nb["cells"]=C; nb.metadata["kernelspec"]={"name":"python3","display_name":"Python 3","language":"python"}
nbf.write(nb,"notebooks/04_nlp_eda_audit.ipynb"); print("ok")
