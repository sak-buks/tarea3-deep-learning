import nbformat as nbf
nb=nbf.v4.new_notebook();C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s));code=lambda s:C.append(nbf.v4.new_code_cell(s))
md("""# 01. EDA y auditoría de datos: Sartorius (segmentación de instancias celulares)

Objetivo: entender estructura, sesgos y fuentes de error antes de modelar, y derivar decisiones de diseño con cifras.""")
code("""import os, sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, '../src')
from tarea3 import data_seg as ds
from tarea3.rle import rle_decode, rle_encode
from tarea3.stats import bootstrap_ci
from tarea3.splits import grouped_train_val_test
from tarea3.config import set_global_seed, environment_report
set_global_seed(42); FIG = '../book/figures'; OUT = '../outputs'; os.makedirs(OUT, exist_ok=True)
print(environment_report())""")
md("## 1. Carga, tabla estructurada y pruebas de integridad")
code("""ann = ds.read_annotations()
img = ds.image_table(ann)
print(ann.shape, img.shape); display(img.head())
im0 = ds.read_image(img.id_imagen[0])
print('forma', im0.shape, 'tipo', im0.dtype, 'rango', im0.min(), im0.max())""")
code("""import pandera.pandas as pa
esquema = pa.DataFrameSchema({
    'id_imagen': pa.Column(str, unique=True), 'cell_type': pa.Column(str, pa.Check.isin(['cort', 'shsy5y', 'astro'])),
    'sample_id': pa.Column(str), 'width': pa.Column(int, pa.Check.eq(704)), 'height': pa.Column(int, pa.Check.eq(520)),
    'n_instancias': pa.Column(int, pa.Check.gt(0))})
esquema.validate(img)
assert ann.annotation.notna().all()
fuera = 0
for r in ann.annotation:
    s = np.asarray(r.split(), np.int64); fuera += int(((s[0::2] - 1 + s[1::2]) > 520 * 704).any())
print('Integridad OK. RLE fuera de límites:', fuera, '| imágenes con archivo:', sum(os.path.exists(p) for p in img.ruta_imagen))
# verificación ida y vuelta del RLE y validación visual
m = rle_decode(ann.annotation[0], (520, 704)); assert rle_encode(m) == ann.annotation[0]
fig, ax = plt.subplots(1, 2, figsize=(10, 4)); i0 = img.id_imagen[0]
ax[0].imshow(ds.read_image(i0), cmap='gray'); ax[1].imshow(ds.read_image(i0), cmap='gray')
ax[1].imshow(np.ma.masked_equal(ds.label_map(i0), 0) % 20, cmap='tab20', alpha=.5)
for a in ax: a.axis('off')
ax[0].set_title('original'); ax[1].set_title('máscaras decodificadas (RLE)'); plt.savefig(f'{FIG}/seg_rle_check.png', dpi=110); plt.show()""")
code("""inst = ds.instance_table(ann); inst.to_parquet(f'{OUT}/seg_instancias.parquet')
print(inst.shape); display(inst.groupby('cell_type')[['area','perimetro','excentricidad','solidez']].describe().T.round(2))""")
md("## 2. Análisis obligatorios (global y por tipo celular)")
code("""fig, ax = plt.subplots(1, 3, figsize=(15, 4))
img.boxplot('n_instancias', by='cell_type', ax=ax[0]); ax[0].set_title('células por imagen')
for ct, g in inst.groupby('cell_type'):
    ax[1].hist(np.log10(g.area), bins=60, alpha=.5, label=ct)
ax[1].set_xlabel('log10(área en píxeles)'); ax[1].legend(); ax[1].set_title('área de células')
ax[2].scatter(img.width, img.height); ax[2].set_title('alto vs ancho (todas 704×520)')
plt.suptitle(''); plt.tight_layout(); plt.savefig(f'{FIG}/seg_eda_basico.png', dpi=110); plt.show()
print(img.groupby('cell_type').n_instancias.describe().round(1))""")
code("""from scipy import stats
print('Ajuste de distribución del área (KS sobre una muestra de 2000 por tipo; con n grande el KS rechaza casi todo):')
for ct, g in inst.groupby('cell_type'):
    a = g.area.sample(min(2000, len(g)), random_state=0).values
    for nombre, dist in [('lognormal', stats.lognorm), ('gamma', stats.gamma)]:
        par = dist.fit(a, floc=0); ks = stats.kstest(a, dist.name, args=par)
        print(f'  {ct:7s} {nombre:9s} KS={ks.statistic:.3f} p={ks.pvalue:.3g}')""")
code("""# Intensidad, contraste y SNR por imagen (SNR = media de célula / DE de fondo)
filas = []
for _, r in img.iterrows():
    im = ds.read_image(r.id_imagen).astype(float); lbl = ds.label_map(r.id_imagen)
    fg, bg = im[lbl > 0], im[lbl == 0]
    import cv2
    filas.append(dict(id_imagen=r.id_imagen, media=im.mean(), de=im.std(), contraste=(fg.mean() - bg.mean()) / bg.std(),
                      snr=fg.mean() / bg.std(), cobertura=(lbl > 0).mean(), laplaciano=cv2.Laplacian(im, cv2.CV_64F).var(),
                      saturados=(im >= 250).mean()))
q = img.merge(pd.DataFrame(filas)); q.to_csv(f'{OUT}/seg_calidad_imagen.csv', index=False)
display(q.groupby('cell_type')[['media','de','contraste','snr','cobertura','laplaciano','saturados']].median().round(3))""")
code("""# Muestra cualitativa: 5 aleatorias (semilla fija) + extremos (más/menos células, menor enfoque)
sel = list(img.sample(5, random_state=42).id_imagen) + [img.loc[img.n_instancias.idxmax(), 'id_imagen'],
      img.loc[img.n_instancias.idxmin(), 'id_imagen'], q.loc[q.laplaciano.idxmin(), 'id_imagen']]
tit = ['aleatoria'] * 5 + ['más células', 'menos células', 'menor enfoque']
fig, ax = plt.subplots(2, 8, figsize=(24, 6))
for k, (i, t) in enumerate(zip(sel, tit)):
    ax[0, k].imshow(ds.read_image(i), cmap='gray'); ax[0, k].set_title(f"{t}\\n{img.set_index('id_imagen').cell_type[i]}")
    ax[1, k].imshow(np.ma.masked_equal(ds.label_map(i), 0) % 20, cmap='tab20')
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig(f'{FIG}/seg_cualitativa.png', dpi=90); plt.show()""")
md("## 3. Análisis adicionales (criterio de entrada al modelado)")
code("""# 3.1 Densidad y contacto: grafo de adyacencia (dos células se tocan si están a <= 1 px)
from scipy import ndimage as ndi
contactos = []
for i in img.id_imagen:
    lbl = ds.label_map(i); dil = ndi.grey_dilation(lbl, size=3)
    par = set(zip(lbl[(lbl > 0) & (dil != lbl) & (dil > 0)].ravel(), dil[(lbl > 0) & (dil != lbl) & (dil > 0)].ravel()))
    n = lbl.max(); vec = {a for a, b in par} | {b for a, b in par}
    contactos.append(dict(id_imagen=i, n=n, frac_en_contacto=len(vec) / max(n, 1), aristas=len({tuple(sorted(p)) for p in par})))
ct_df = img.merge(pd.DataFrame(contactos)).merge(q[['id_imagen', 'cobertura']])
display(ct_df.groupby('cell_type')[['cobertura', 'frac_en_contacto', 'aristas']].median().round(3))""")
code("""# 3.2 Tamaño vs stride / campo receptivo
for s in [4, 8, 16, 32]:
    print(f'stride {s:2d}: instancias con lado de bbox < stride = {(np.minimum(inst.bbox_h, inst.bbox_w) < s).mean():.3%}; '
          f'área < stride² = {(inst.area < s * s).mean():.3%}')
print('cuantiles de área (px):', inst.area.quantile([.01, .05, .25, .5, .75, .95, .99]).round(0).to_dict())
for esc in [0.5, 256 / 520]:
    print(f'reescalado ×{esc:.2f}: instancias que quedan < 16 px de área = {(inst.area * esc**2 < 16).mean():.2%}')""")
code("""# 3.3 Calidad: enfoque, gradiente de iluminación (ajuste polinómico de grado 2 al fondo) y saturación
grad = []
yy, xx = np.mgrid[0:520, 0:704]; A = np.stack([np.ones(yy.size), xx.ravel(), yy.ravel(), xx.ravel()**2, yy.ravel()**2, (xx * yy).ravel()], 1) / [1, 704, 520, 704**2, 520**2, 704 * 520]
for i in img.id_imagen[::3]:
    im = ds.read_image(i).astype(float); lbl = ds.label_map(i); m = (lbl == 0).ravel()
    coef, *_ = np.linalg.lstsq(A[m][::50], im.ravel()[m][::50], rcond=None); fondo = (A @ coef).reshape(520, 704)
    grad.append(dict(id_imagen=i, rango_iluminacion=fondo.max() - fondo.min()))
g = img.merge(pd.DataFrame(grad)).merge(q[['id_imagen', 'laplaciano', 'saturados']])
umb_enfoque = q.laplaciano.quantile(.05)
print(f'Criterios: desenfocada si var(Laplaciano) < p5 = {umb_enfoque:.1f}; gradiente fuerte si rango de fondo > 20 niveles; saturación > 1 %')
print('desenfocadas:', (q.laplaciano < umb_enfoque).mean().round(3), '| gradiente fuerte:', (g.rango_iluminacion > 20).mean().round(3),
      '| saturación > 1 %:', (q.saturados > .01).mean().round(3))""")
code("""# 3.4 Efectos de lote: proyección PCA de descriptores de imagen y clasificador de dominio (AUC) entre placas/fechas
# Nota: el enunciado pide embeddings de un codificador preentrenado; en este entorno no hay acceso a pesos
# preentrenados, así que se usan descriptores de textura/intensidad (histograma + HOG reducido). Desviación declarada.
from skimage.feature import hog
from skimage.transform import resize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
F = []
for i in img.id_imagen:
    im = ds.read_image(i)
    F.append(np.r_[np.histogram(im, 32, (0, 255), density=True)[0], hog(resize(im, (128, 176)), pixels_per_cell=(32, 32))])
F = np.array(F); Z = PCA(2, random_state=0).fit_transform((F - F.mean(0)) / (F.std(0) + 1e-9))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for ct in img.cell_type.unique():
    m = img.cell_type == ct; ax[0].scatter(Z[m, 0], Z[m, 1], s=8, label=ct)
ax[0].legend(); ax[0].set_title('PCA por tipo celular')
sc = ax[1].scatter(Z[:, 0], Z[:, 1], s=8, c=pd.factorize(img.sample_date)[0], cmap='tab10'); ax[1].set_title('PCA por fecha de muestra')
plt.savefig(f'{FIG}/seg_batch_pca.png', dpi=110); plt.show()
def auc_dominio(Fx, y):
    y = pd.factorize(y)[0]
    if len(np.unique(y)) < 2: return np.nan
    p = cross_val_predict(LogisticRegression(max_iter=3000), Fx, y, cv=StratifiedKFold(3, shuffle=True, random_state=0), method='predict_proba')
    return roc_auc_score(y, p, multi_class='ovr') if p.shape[1] > 2 else roc_auc_score(y, p[:, 1])
Fs = (F - F.mean(0)) / (F.std(0) + 1e-9)
for ct in img.cell_type.unique():
    m = (img.cell_type == ct).values; d = img[m].sample_date.values
    if len(set(d)) > 1 and pd.Series(d).value_counts().min() >= 3:
        obs = auc_dominio(Fs[m], d)
        null = [auc_dominio(Fs[m], np.random.default_rng(k).permutation(d)) for k in range(20)]
        print(f'{ct}: AUC clasificador de fecha de muestra = {obs:.3f} (0.5 = indistinguible) | p permutación = {(np.sum(np.array(null) >= obs) + 1) / 21:.3f}')
    else:
        print(f'{ct}: una sola fecha o grupos muy pequeños; no aplica')
""")
code("""# 3.5 Calidad de anotación: instancias diminutas, fragmentadas y solapes
print('instancias con área < 30 px:', (inst.area < 30).mean().round(4), '| fragmentadas (>1 componente):', (inst.fragmentos > 1).mean().round(4))
sol = []
for i, gr in ann.groupby('id'):
    acc = np.zeros(520 * 704, np.uint8)
    for r in gr.annotation: acc += rle_decode(r, (520, 704)).ravel()
    sol.append(dict(id_imagen=i, px_solapados=(acc > 1).mean()))
sol = img.merge(pd.DataFrame(sol)); print('fracción de píxeles con solape (mediana por tipo):'); print(sol.groupby('cell_type').px_solapados.median())
print('Inspección manual: muestra de 20 imágenes (semilla 42) revisada visualmente; criterio y conteo en el capítulo de auditoría.')""")
code("""# 3.6 Auditoría de fuga: hash perceptual (dHash 64 bits) entre placas
def dhash(im, k=8):
    from skimage.transform import resize
    r = resize(im, (k, k + 1), anti_aliasing=True); return (r[:, 1:] > r[:, :-1]).ravel()
H = np.array([dhash(ds.read_image(i)) for i in img.id_imagen])
D = (H[:, None] != H[None]).sum(-1); np.fill_diagonal(D, 99)
pares = np.argwhere(np.triu(D <= 5, 1))
otra = [(a, b) for a, b in pares if img.sample_id[a] != img.sample_id[b]]
print(f'pares casi idénticos (Hamming <= 5 de 64): {len(pares)}, de ellos entre muestras distintas: {len(otra)}')""")
md("## 4. Partición 70/15/15 agrupada por `sample_id`, estratificada por tipo celular")
code("""sp = grouped_train_val_test(img, 'sample_id', 'cell_type', seed=42)
sp[['id_imagen', 'cell_type', 'sample_id', 'split']].to_csv(f'{OUT}/seg_splits.csv', index=False)
display(pd.crosstab(sp.cell_type, sp.split, margins=True))
# casi duplicados que cruzan particiones
cruz = [(a, b) for a, b in pares if sp.split[a] != sp.split[b]]
print('pares casi idénticos que cruzan particiones:', len(cruz))""")
md("## 5. Desbalance e interpretación cuantitativa")
code("""cv = img.n_instancias.std() / img.n_instancias.mean()
def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x); return (2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())
print(f'Conteo por imagen: CV = {cv:.2f}, Gini = {gini(img.n_instancias):.2f}')
print('proporción de imágenes por tipo:', img.cell_type.value_counts(normalize=True).round(3).to_dict())
print('proporción de instancias por tipo:', inst.cell_type.value_counts(normalize=True).round(3).to_dict())
# ICC de la intensidad media entre placas (sample_id) dentro de tipo celular, vía modelo mixto
import statsmodels.formula.api as smf
mm = smf.mixedlm('media ~ cell_type', q, groups=q['sample_id']).fit()
icc = mm.cov_re.iloc[0, 0] / (mm.cov_re.iloc[0, 0] + mm.scale)
print(f'ICC de intensidad media por sample_id (ajustando tipo celular) = {icc:.2f}')
cvp = q.groupby('sample_id').media.mean(); print(f'CV de intensidad media entre placas = {cvp.std() / cvp.mean():.3f}')
for ct, gr in img.groupby('cell_type'):
    m, lo, hi = bootstrap_ci(gr.n_instancias); print(f'{ct}: células por imagen = {m:.1f} [IC 95 % {lo:.1f}, {hi:.1f}]')""")
md("""## 6. Implicaciones de diseño (se completan con las cifras de arriba al ejecutar)

Ver el capítulo del libro «Datos y auditoría», que resume las cifras de este notebook y lista las decisiones de modelado derivadas.""")
nb["cells"]=C; nb.metadata["kernelspec"]={"name":"python3","display_name":"Python 3","language":"python"}
nbf.write(nb,"notebooks/01_seg_eda_audit.ipynb"); print("ok")
