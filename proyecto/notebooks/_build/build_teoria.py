"""Genera notebooks/teoria_4_8_23.ipynb (fundamentos teóricos obligatorios, sección 4.8.23)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# Fundamentos teóricos obligatorios (sección 4.8.23)

Cada punto se resuelve analíticamente y se verifica numéricamente en una celda de código.
Todas las celdas usan solo NumPy/SciPy/scikit-learn y una semilla fija, de modo que el notebook se ejecuta de arriba abajo.""")
code(r"""import numpy as np, time
from scipy import stats
import matplotlib.pyplot as plt
rng = np.random.default_rng(42)""")

# ---------------- 1 ----------------
md(r"""## 1. Relación Dice–IoU

Sean $A$ (predicción) y $B$ (referencia) conjuntos de píxeles, $I=|A\cap B|$ y $U=|A\cup B|$.

$$D=\frac{2I}{|A|+|B|},\qquad J=\frac{I}{U}.$$

**Demostración.** Por inclusión–exclusión, $|A|+|B| = U + I$. Entonces
$$D=\frac{2I}{U+I}=\frac{2\,(I/U)}{1+I/U}=\frac{2J}{1+J}.$$

**Monotonía.** $f(J)=\frac{2J}{1+J}$ tiene $f'(J)=\frac{2}{(1+J)^2}>0$ en $[0,1]$, así que $f$ es estrictamente creciente:
para un mismo par (predicción, referencia), ordenar modelos por Dice o por IoU da el mismo ranking.

**Al promediar sobre imágenes no se conserva.** $f$ es cóncava ($f''(J)=-4/(1+J)^3<0$), y por Jensen
$\overline{D}=\overline{f(J)}\le f(\overline{J})$, con una brecha que depende de la dispersión de $J$.
Un modelo con IoU medio mayor pero más disperso puede quedar por debajo en Dice medio.

**Contraejemplo.** Modelo A: $J=(0.50,\,0.50)$ en dos imágenes. Modelo B: $J=(0.10,\,0.95)$.
IoU medio: A = 0.500, B = 0.525 (gana B). Dice medio: A = 0.667, B = 0.578 (gana A).""")
code(r"""def dice_iou(p, g):
    p, g = p.astype(bool), g.astype(bool)
    I = (p & g).sum(); U = (p | g).sum()
    return 2 * I / (p.sum() + g.sum()), I / U

# verificación de D = 2J/(1+J) en 10 000 pares aleatorios de máscaras
err = 0
for _ in range(10_000):
    g = rng.random((16, 16)) < rng.uniform(0.05, 0.6)
    p = rng.random((16, 16)) < rng.uniform(0.05, 0.6)
    if not (p | g).any():
        continue
    D, J = dice_iou(p, g)
    err = max(err, abs(D - 2 * J / (1 + J)))
print(f"máx |D - 2J/(1+J)| en 10 000 pares: {err:.2e}")

# contraejemplo construido con máscaras reales: referencia de 100 píxeles
def mascara_con_iou(J, n=100, tam=400):
    # predicción que contiene k píxeles de la referencia y ningún falso positivo -> J = k/n
    g = np.zeros(tam, bool); g[:n] = True
    p = np.zeros(tam, bool); p[:int(round(J * n))] = True
    return p, g

for nombre, Js in {"A": (0.50, 0.50), "B": (0.10, 0.95)}.items():
    res = [dice_iou(*mascara_con_iou(J)) for J in Js]
    print(f"Modelo {nombre}: IoU medio = {np.mean([r[1] for r in res]):.3f}, "
          f"Dice medio = {np.mean([r[0] for r in res]):.3f}")""")

# ---------------- 2 ----------------
md(r"""## 2. Gradiente de la pérdida Dice suave

$$L_{Dice}=1-\frac{N}{M},\qquad N=2\sum_i p_i g_i+\epsilon,\qquad M=\sum_i p_i+\sum_i g_i+\epsilon.$$

Derivando el cociente respecto a $p_i$ (con $\partial N/\partial p_i = 2g_i$ y $\partial M/\partial p_i = 1$):
$$\frac{\partial L_{Dice}}{\partial p_i}=-\frac{2g_i M - N}{M^2}=\frac{N-2g_iM}{M^2}.$$

- En un píxel de célula ($g_i=1$): $\frac{N-2M}{M^2}<0$, empuja $p_i$ hacia arriba.
- En un píxel de fondo ($g_i=0$): $\frac{N}{M^2}>0$, empuja $p_i$ hacia abajo.

**Foreground mínimo.** Si la célula ocupa una fracción diminuta, $M$ es pequeño y el gradiente escala como $1/M$:
la pérdida no se diluye en el fondo (a diferencia de la entropía cruzada), pero se vuelve inestable y muy sensible a pocos píxeles;
$\epsilon$ actúa como regularizador. Con la **entropía cruzada** promediada sobre $P$ píxeles,
$\partial L_{CE}/\partial z_i=(p_i-g_i)/P$ (respecto al logit), así que el fondo, que es la mayoría, domina la suma.
La **pérdida focal** $-(1-p_t)^\gamma\log p_t$ reduce el peso de los píxeles fáciles (casi todo el fondo) y deja el gradiente a los difíciles.""")
code(r"""def dice_loss(p, g, eps=1.0):
    return 1 - (2 * (p * g).sum() + eps) / (p.sum() + g.sum() + eps)

def dice_grad(p, g, eps=1.0):
    N = 2 * (p * g).sum() + eps; M = p.sum() + g.sum() + eps
    return (N - 2 * g * M) / M**2

p = rng.random(200); g = (rng.random(200) < 0.1).astype(float)
h = 1e-6; num = np.empty_like(p)
for i in range(len(p)):
    e = np.zeros_like(p); e[i] = h
    num[i] = (dice_loss(p + e, g) - dice_loss(p - e, g)) / (2 * h)
print(f"máx |gradiente analítico - diferencias finitas| = {np.abs(num - dice_grad(p, g)).max():.2e}")

# magnitud del gradiente en un píxel de célula vs fracción de foreground (imagen de 10 000 píxeles)
print("fracción fg | |dL_Dice/dp| (fg) | |dL_CE/dz| (fg, media sobre píxeles)")
for frac in [0.5, 0.1, 0.01, 0.001]:
    P = 10_000; g = np.zeros(P); g[: int(P * frac)] = 1; p = np.full(P, 0.3)
    print(f"{frac:>10} | {abs(dice_grad(p, g)[0]):.2e} | {abs((p[0] - 1) / P):.2e}")""")

# ---------------- 3 ----------------
md(r"""## 3. Desbalance y métricas de píxel

Sea $\pi$ la proporción de píxeles de célula. Un clasificador **trivial** que predice siempre fondo:

- Exactitud $=1-\pi\to 1$ cuando $\pi\to 0$: parece perfecto sin detectar nada.
- Balanced accuracy $=\tfrac12(\text{recall}+\text{especificidad})=\tfrac12(0+1)=0.5$.
- AUC-ROC de un puntaje constante $=0.5$.
- Precisión promedio (área bajo Precision–Recall) de un puntaje sin información $\approx\pi\to 0$.

Para un clasificador **casi trivial** con discriminación fija (puntajes $\mathcal N(\mu,1)$ en célula y $\mathcal N(0,1)$ en fondo),
el AUC-ROC no depende de $\pi$ (solo compara pares célula–fondo), mientras que la precisión, y por tanto el AUC-PR,
cae con $\pi$ porque el número de falsos positivos escala con $(1-\pi)$. Por eso la curva PR es más informativa en este régimen:
su línea base es $\pi$ y muestra cuánto cuesta en falsos positivos encontrar las pocas células.""")
code(r"""from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, accuracy_score
n = 200_000
print("   π     | exactitud(trivial) | bal.acc(trivial) | AUC-ROC (μ=2) | AUC-PR (μ=2) | AUC-PR base π")
for pi in [0.3, 0.1, 0.01, 0.001]:
    y = (rng.random(n) < pi).astype(int)
    triv = np.zeros(n, int)
    s = rng.normal(0, 1, n) + 2.0 * y
    print(f"{pi:>8} | {accuracy_score(y, triv):.4f}             | {balanced_accuracy_score(y, triv):.2f}             "
          f"| {roc_auc_score(y, s):.3f}         | {average_precision_score(y, s):.3f}        | {y.mean():.4f}")""")

# ---------------- 4 ----------------
md(r"""## 4. Sesgo de la validación cruzada

Si se evalúan $K$ configuraciones con estimaciones ruidosas $\hat R_k=R_k+e_k$ y se reporta $\max_k \hat R_k$,
entonces $\mathbb E[\max_k \hat R_k]\ge \max_k \mathbb E[\hat R_k]$ (el máximo es convexo; Jensen).
El ruido que favoreció a la configuración ganadora se reporta como si fuera rendimiento: el resultado es optimista,
y el sesgo crece con $K$ y con la varianza de la estimación (pocos datos).

La **validación anidada** separa los dos usos de los datos: el bucle interno elige hiperparámetros y el externo
evalúa esa elección en datos que no participaron en ella, de modo que la estimación externa es (casi) insesgada para el
procedimiento completo de "buscar y entrenar".

**Estimación empírica** con un modelo ligero (SVM con kernel RBF, rejilla de 12 configuraciones) sobre datos sintéticos pequeños,
repetida 15 veces: sesgo = puntaje de la mejor configuración en CV plana − puntaje de la CV anidada.""")
code(r"""from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.svm import SVC
grid = {"C": [0.1, 1, 10, 100], "gamma": [0.01, 0.1, 1]}
sesgos = []
for r in range(15):
    X, y = make_classification(n_samples=120, n_features=20, n_informative=4, flip_y=0.1, random_state=r)
    inner = StratifiedKFold(5, shuffle=True, random_state=r); outer = StratifiedKFold(5, shuffle=True, random_state=100 + r)
    gs = GridSearchCV(SVC(), grid, cv=inner).fit(X, y)
    plana = gs.best_score_
    anidada = cross_val_score(GridSearchCV(SVC(), grid, cv=inner), X, y, cv=outer).mean()
    sesgos.append(plana - anidada)
sesgos = np.array(sesgos)
b = rng.choice(sesgos, size=(10_000, len(sesgos))).mean(1)
print(f"sesgo optimista medio = {sesgos.mean():.3f} [IC 95 % bootstrap {np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}] "
      f"(exactitud; 15 repeticiones, n=120)")""")

# ---------------- 5 ----------------
md(r"""## 5. Calibración

**ECE** (expected calibration error): se agrupan las predicciones en $B$ intervalos de confianza $\{I_b\}$ y
$$\text{ECE}=\sum_{b=1}^{B}\frac{|I_b|}{n}\,\big|\text{acc}(I_b)-\text{conf}(I_b)\big|.$$
**Puntaje de Brier**: $\text{BS}=\frac1n\sum_{i}\sum_{k}(\hat p_{ik}-y_{ik})^2$ (error cuadrático de la probabilidad; es una regla propia).

**La temperatura no cambia el arg max.** Para $T>0$, $\text{softmax}(z/T)_k=\frac{e^{z_k/T}}{\sum_j e^{z_j/T}}$.
El denominador es común a todas las clases y $x\mapsto e^{x/T}$ es estrictamente creciente, así que
$z_a>z_b\iff \text{softmax}(z/T)_a>\text{softmax}(z/T)_b$. El orden de las clases se conserva y la exactitud no cambia.

**Pero sí cambia la NLL.** $\text{NLL}(T)=-\frac1n\sum_i\big[z_{i,y_i}/T-\log\sum_j e^{z_{ij}/T}\big]$, y
$$\frac{d\,\text{NLL}}{dT}=\frac{1}{nT^2}\sum_i\big(z_{i,y_i}-\mathbb E_{\hat p_i}[z_i]\big),$$
que en general no es cero: la NLL depende de $T$, y su mínimo en validación es la temperatura del *temperature scaling*.""")
code(r"""from scipy.optimize import minimize_scalar
from scipy.special import softmax, log_softmax
n, K = 5000, 4
y = rng.integers(0, K, n)
z = rng.normal(0, 1, (n, K)); z[np.arange(n), y] += 1.5; z *= 3.0      # logits sobreconfiados
nll = lambda T: -log_softmax(z / T, axis=1)[np.arange(n), y].mean()
def ece(p, y, B=15):
    conf, acc = p.max(1), (p.argmax(1) == y)
    e = 0
    for lo, hi in zip(np.linspace(0, 1, B + 1)[:-1], np.linspace(0, 1, B + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e
Topt = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
for T in [1.0, Topt]:
    p = softmax(z / T, axis=1)
    print(f"T={T:.3f}: exactitud={(p.argmax(1) == y).mean():.4f}  NLL={nll(T):.4f}  ECE={ece(p, y):.4f}  "
          f"Brier={((p - np.eye(K)[y])**2).sum(1).mean():.4f}")
print("¿arg max idéntico para T=1 y T óptima?", bool((z.argmax(1) == (z / Topt).argmax(1)).all()))""")

# ---------------- 6 ----------------
md(r"""## 6. Complejidad

Sea una imagen $H\times W$ y canales $C$; una secuencia de longitud $n$ (o $L$), dimensión de modelo $d$ y estado oculto $h$.

| Arquitectura | Tiempo | Memoria (activaciones) |
|---|---|---|
| Convolución $k\times k$, $C\to C$ | $O(HW\,C^2k^2)$ | $O(HWC)$ |
| U-Net++ (profundidad $\ell$, canales duplicados por nivel, resolución dividida por 4) | $O(HW\,C_0^2k^2\,\ell)$: cada nivel cuesta $\tfrac{(2C)^2}{4}=C^2$ veces el anterior, y las conexiones densas anidadas añaden $O(\ell^2)$ nodos en total, todos lineales en $HW$ | $O(HW\,C_0\,\ell)$, dominada por los niveles de alta resolución que se guardan para las conexiones |
| BiLSTM | $O(L\cdot 4h(h+d))$ por dirección, **secuencial en $L$** (no paraleliza en el tiempo) | $O(Lh)$ |
| Auto-atención | $O(n^2 d + n d^2)$ | $O(n^2)$ por la matriz de atención |

La conclusión práctica: U-Net++ y BiLSTM escalan linealmente con el tamaño de entrada ($HW$ o $L$), la auto-atención cuadráticamente en $n$.
Abajo se verifica la pendiente en escala log–log con implementaciones NumPy en CPU de una convolución, una celda LSTM y una capa de atención
(se mide la operación central, no los modelos completos; las mediciones de los modelos reales en GPU van en la sección de eficiencia).""")
code(r"""def t(f, rep=3):
    f(); s = time.perf_counter()
    for _ in range(rep): f()
    return (time.perf_counter() - s) / rep

def conv(x, w):           # convolución 3x3 C->C por im2col
    H, W_, C = x.shape; xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    cols = np.stack([xp[i:i + H, j:j + W_] for i in range(3) for j in range(3)], -2).reshape(H * W_, 9 * C)
    return cols @ w

def lstm(x, Wx, Wh):      # celda LSTM, recorrido secuencial
    h = np.zeros(Wh.shape[1]); c = np.zeros_like(h)
    sig = lambda v: 1 / (1 + np.exp(-v))
    for xt in x:
        f, i, o, g = np.split(Wx @ xt + Wh @ h, 4)
        c = sig(f) * c + sig(i) * np.tanh(g)
        h = sig(o) * np.tanh(c)
    return h

def attn(X):
    Q = K = V = X; S = Q @ K.T / np.sqrt(X.shape[1]); S -= S.max(1, keepdims=True)
    P = np.exp(S); P /= P.sum(1, keepdims=True); return P @ V

C, d, hdim = 16, 64, 32
w = rng.normal(size=(9 * C, C))
Wx = rng.normal(size=(4 * hdim, d)) * 0.1; Wh = rng.normal(size=(4 * hdim, hdim)) * 0.1
res = {}
lados = [64, 128, 256, 512]
res["conv (vs HW)"] = ([s * s for s in lados], [t(lambda s=s: conv(rng.normal(size=(s, s, C)), w)) for s in lados])
Ls = [250, 500, 1000, 2000]
res["LSTM (vs L)"] = (Ls, [t(lambda L=L: lstm(rng.normal(size=(L, d)), Wx, Wh)) for L in Ls])
ns = [256, 512, 1024, 2048]
res["atención (vs n)"] = (ns, [t(lambda n=n: attn(rng.normal(size=(n, d)))) for n in ns])
for k, (xs, ts) in res.items():
    pend = np.polyfit(np.log(xs), np.log(ts), 1)[0]
    print(f"{k:16s} pendiente log-log = {pend:.2f}   (teórica: {'2' if 'atención' in k else '1'})")""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/teoria_4_8_23.ipynb")
print("ok")
