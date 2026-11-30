import nbformat as nbf
nb=nbf.v4.new_notebook();C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s));code=lambda s:C.append(nbf.v4.new_code_cell(s))
md(r"""# Ejercicios 4.8.1–4.8.17: LSTM escalar y word2vec skip-gram

El enunciado pide resolverlos con lápiz, papel y calculadora. Este notebook reproduce las mismas operaciones paso a paso
(cuatro decimales al mostrar, logaritmo natural, descenso por lote completo, actualización simultánea) y sirve como versión
en computador, sujeta a la aprobación del profesor. Los gradientes del Ejercicio 1 se verifican contra diferencias finitas.""")
code(r"""import numpy as np, pandas as pd
pd.set_option("display.float_format", "{:.4f}".format)
sig = lambda z: 1 / (1 + np.exp(-z))""")
md(r"""## Ejercicio 1: LSTM para análisis de sentimiento (4.8.2–4.8.9)

Datos: A = "great movie" (y=1), B = "awful movie" (y=0); $x(\text{great})=1$, $x(\text{awful})=-1$, $x(\text{movie})=0.5$; $h_0=s_0=0$; $\eta=3$.
Celda: $f_n,i_n,o_n=\sigma(u x_n+w h_{n-1}+b)$, $\tilde s_n=\tanh(\cdot)$, $s_n=f_ns_{n-1}+i_n\tilde s_n$, $h_n=o_n\tanh s_n$; salida $\hat y=\sigma(vh_2+c)$.""")
code(r"""names = ['uf','wf','bf','ui','wi','bi','us','ws','bs','uo','wo','bo','v','c']
theta0 = dict(uf=.7, wf=-.2, bf=.5, ui=-.2, wi=.7, bi=.9, us=-.5, ws=.9, bs=.3, uo=.1, wo=-.3, bo=.8, v=-1., c=.8)
X = {'A': ([1.0, 0.5], 1), 'B': ([-1.0, 0.5], 0)}

def forward(th, x):
    h = s = 0.0; cache = []
    for xn in x:
        f = sig(th['uf']*xn + th['wf']*h + th['bf']); i = sig(th['ui']*xn + th['wi']*h + th['bi'])
        st = np.tanh(th['us']*xn + th['ws']*h + th['bs']); o = sig(th['uo']*xn + th['wo']*h + th['bo'])
        hp, sp = h, s; s = f*s + i*st; h = o*np.tanh(s)
        cache.append(dict(x=xn, hp=hp, sp=sp, f=f, i=i, st=st, o=o, s=s, h=h))
    return cache

def bptt(th, x, y):
    cache = forward(th, x); h2 = cache[-1]['h']
    z = th['v']*h2 + th['c']; yh = sig(z); L = -(y*np.log(yh) + (1-y)*np.log(1-yh))
    g = dict.fromkeys(names, 0.0); dz = yh - y; g['v'] = dz*h2; g['c'] = dz
    dh = dz*th['v']; ds_next = f_next = 0.0
    for n in (1, 0):                       # n=2 y luego n=1 (índices 1 y 0)
        k = cache[n]
        do = dh*np.tanh(k['s']); ds = dh*k['o']*(1 - np.tanh(k['s'])**2) + f_next*ds_next
        d = dict(f=ds*k['sp']*k['f']*(1-k['f']), i=ds*k['st']*k['i']*(1-k['i']),
                 s=ds*k['i']*(1-k['st']**2), o=do*k['o']*(1-k['o']))
        for q in 'fiso':
            g['u'+q] += d[q]*k['x']; g['w'+q] += d[q]*k['hp']; g['b'+q] += d[q]
        dh = sum(th['w'+q]*d[q] for q in 'fiso'); ds_next, f_next = ds, k['f']
    return cache, z, yh, L, g""")
code(r"""# verificación de los 14 gradientes contra diferencias finitas en theta(0)
Ltot = lambda th: np.mean([bptt(th, x, y)[3] for x, y in X.values()])
G = {n: np.mean([bptt(theta0, x, y)[4][n] for x, y in X.values()]) for n in names}
err = 0
for n in names:
    a, b = dict(theta0), dict(theta0); a[n] += 1e-6; b[n] -= 1e-6
    err = max(err, abs((Ltot(a) - Ltot(b))/2e-6 - G[n]))
print(f"máx |analítico - diferencias finitas| = {err:.1e}")""")
code(r"""th = dict(theta0); T1 = []; T2 = []; T3 = {n: [] for n in names}; grads = {}
for k in range(5):
    for n in names: T3[n].append(th[n])
    G = dict.fromkeys(names, 0.0); fila = {'k': k}; Ls = []
    for key, (x, y) in X.items():
        cache, z, yh, L, g = bptt(th, x, y); Ls.append(L)
        for n_, c in enumerate(cache, 1):
            T1.append(dict(k=k, seq=key, n=n_, x=c['x'], f=c['f'], i=c['i'], s_tilde=c['st'], o=c['o'], s=c['s'], h=c['h']))
        fila.update({f'z_{key}': z, f'yhat_{key}': yh, f'L_{key}': L})
        for n in names: G[n] += g[n]/2
    fila['L'] = np.mean(Ls); fila['A_correcta'] = fila['yhat_A'] > .5; fila['B_correcta'] = fila['yhat_B'] < .5
    fila['converge'] = fila['L'] < .20 and fila['A_correcta'] and fila['B_correcta']
    T2.append(fila); grads[k] = G
    if k < 4:
        for n in names: th[n] -= 3.0*G[n]
print("Tabla 1. Pasada hacia adelante"); display(pd.DataFrame(T1))
print("Tabla 2. Pérdida y clasificación"); display(pd.DataFrame(T2))
print("Tabla 3. Trayectoria de los 14 pesos"); display(pd.DataFrame(T3, index=[f'k={k}' for k in range(5)]).T)
print("Gradiente promedio en k=0"); display(pd.Series(grads[0]))""")
md(r"""**Convergencia.** El criterio ($L^{(k)}<0.20$ y ambas secuencias bien clasificadas) falla en $k=3$ ($L=0.2537$) y se cumple en $k=4$ ($L=0.1846$), como exige el enunciado con $K^*=4$.

**Interpretación (tarea 6).**
- $L^{(k)}$ baja en cada iteración: 0.6440, 0.4820, 0.3567, 0.2537, 0.1846. No todos los pesos son monótonos: $u^i$, $w^i$, $b^s$ y $c$ cambian de dirección (por ejemplo $c$: 0.8000, 0.3245, 0.1558, −0.0155, 0.0539), porque el gradiente de cada peso depende de los demás, que también se mueven.
- $h_2$ es negativo en A y positivo en B en todas las iteraciones. Como $v<0$, $z=vh_2+c$ queda positivo para A y negativo para B: $v$ traduce el signo de $h_2$ en la clase.
- Las dos secuencias comparten $x_2$. Lo único que las distingue en $n=2$ es la memoria que viene de $n=1$, que entra por $s_2=f_2s_1+i_2\tilde s_2$. En $k=4$, $f_2s_1=-0.5406$ (A) y $+0.5995$ (B): la compuerta de olvido, cercana a 0.78, conserva el signo de la primera palabra. Una RNN simple tendría que pasar esa información por $h_1$ a través de $W$ y una tanh.""")
md(r"""## Ejercicio 2: embeddings tipo word2vec (4.8.10–4.8.17)

Corpus "cat sleeps", "dog sleeps"; $V=3$, $N=2$, ventana 1, $M=4$ pares; $\eta=4$; $h=x_c^\top W_1$, $u=hW_2$, $\hat y=\text{softmax}(u)$.

**Cota inferior (tarea 1).** cat y dog tienen un único contexto (entropía 0); sleeps tiene dos contextos con probabilidad 1/2 (entropía $\ln 2$) y es palabra central en 2 de los 4 pares: $L_{min}=\tfrac12\ln 2=0.3466$.""")
code(r"""W1 = np.array([[.2, -.3], [-.1, .4], [.3, .1]]); W2 = np.array([[.1, -.2, .3], [.2, .1, -.1]])
pal = ['cat', 'dog', 'sleeps']; pares = [(0, 2), (2, 0), (1, 2), (2, 1)]; Lmin = .5*np.log(2)
cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
T1, T2, W1h = [], [], []
for k in range(7):
    gW1 = np.zeros_like(W1); gW2 = np.zeros_like(W2); L = 0
    for c, t in pares:
        h = W1[c]; u = h @ W2; yh = np.exp(u)/np.exp(u).sum(); e = yh.copy(); e[t] -= 1
        L += -np.log(yh[t])/4; gW2 += np.outer(h, e)/4; gW1[c] += (W2 @ e)/4
        if k < 6: T1.append(dict(k=k, par=f'{pal[c]}→{pal[t]}', h=np.round(h, 4), u=np.round(u, 4), yhat=np.round(yh, 4),
                                 menos_ln_yt=-np.log(yh[t]), e=np.round(e, 4), W2e=np.round(W2 @ e, 4)))
    T2.append(dict(k=k, L=L, L_menos_Lmin=L - Lmin, **{f'W1_{i+1}{j+1}': W1[i, j] for i in range(3) for j in range(2)},
                   cos_cat_dog=cos(W1[0], W1[1])))
    W1h.append(W1.copy())
    if k < 6: W1, W2 = W1 - 4*gW1, W2 - 4*gW2       # actualización simultánea
print("Tabla 1. Cálculo por iteración"); display(pd.DataFrame(T1))
print("Tabla 2. Trayectoria de la pérdida y de los embeddings"); display(pd.DataFrame(T2))
kstar = {}
for i in range(3):
    for j in range(2):
        kstar[f'{pal[i]} {j+1}'] = next(k for k in range(1, 7) if abs(W1h[k][i, j] - W1h[k-1][i, j]) < .06)
print("Tabla 3. Iteración de convergencia por peso"); display(pd.DataFrame([kstar], index=['k*']))
print("K* =", max(kstar.values()))
for c in range(3):
    u = W1h[6][c] @ W2; print(f"P(·|{pal[c]}) con W(6):", np.round(np.exp(u)/np.exp(u).sum(), 4))""")
md(r"""**Interpretación (tarea 7).**
- cat y dog parten con coseno −0.9417 y terminan en 0.9881 (k=6). Ambas reciben la misma señal, "predice sleeps", a través del mismo $W_2$; sus filas de $W_1$ se mueven en la misma dirección hasta alinearse. Es la hipótesis distribucional: mismo contexto, embedding parecido.
- $L_{min}>0$ porque el contexto de sleeps es irreduciblemente incierto (cat o dog con 1/2). Para cat y dog, $-\ln\hat y_{sleeps}$ solo llega a 0 si $\hat y_{sleeps}=1$, lo que exige logits infinitos; el error $e=\hat y-t$ nunca es exactamente cero y el gradiente de esas filas solo decrece.
- Con $V\approx10^5$, el softmax completo (normalizar sobre todo el vocabulario y propagar a las $V$ columnas de $W_2$) cuesta $O(VN)$ por par. word2vec usa muestreo negativo o softmax jerárquico ($O(\log V)$).""")
nb["cells"]=C; nb.metadata["kernelspec"]={"name":"python3","display_name":"Python 3","language":"python"}
nbf.write(nb,"notebooks/ejercicios_4_8_1_a_17.ipynb"); print("ok")
