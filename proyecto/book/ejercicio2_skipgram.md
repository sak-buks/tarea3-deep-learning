# Ejercicio 2: Skip-gram con softmax completo, paso a paso

Valores a 4 decimales, calculados sin redondeo intermedio (el enunciado acepta ±0.002).

## Fórmulas

Vocabulario: cat (1), dog (2), sleeps (3). Pares (central → contexto): cat→sleeps, sleeps→cat, dog→sleeps, sleeps→dog. $M=4$, $N=2$, $\eta=4.0$.

$$ h=x_c^\top W_1\ (\text{fila } c \text{ de } W_1),\qquad u=hW_2,\qquad \hat y=\text{softmax}(u)=\frac{e^{u}}{\sum_j e^{u_j}} $$
$$ L=\frac1M\sum_{(c,t)}-\ln\hat y_t^{(c)} $$
$$ e=\hat y-t_{\text{onehot}},\qquad \frac{\partial L}{\partial W_2}=\frac1M\sum_{(c,t)}h^\top e,\qquad \frac{\partial L}{\partial W_1}\Big|_{\text{fila } c}=\frac1M\sum_{(c,t)\,:\,\text{central}=c}(W_2e)^\top $$
$$ W_1^{(k+1)}=W_1^{(k)}-\eta\frac{\partial L}{\partial W_1},\qquad W_2^{(k+1)}=W_2^{(k)}-\eta\frac{\partial L}{\partial W_2}\quad(\text{simultánea, con } W_2^{(k)}) $$

## Tarea 1. Cota inferior de la pérdida

cat y dog tienen un solo contexto posible (sleeps): entropía 0. sleeps tiene dos contextos igual de frecuentes (cat y dog, 0.5 cada uno):

$$ H(\text{sleeps})=-\big(0.5\ln 0.5+0.5\ln 0.5\big)=\ln 2=0.6931 $$

sleeps es palabra central en 2 de los 4 pares, así que pesa $2/4$:

$$ L_{min}=\tfrac14\cdot0+\tfrac14\cdot0+\tfrac24\cdot\ln2=\tfrac12\ln 2=\mathbf{0.3466} $$



## Iteración k = 0

$$ W_1^{(0)}=\begin{bmatrix}0.2000&-0.3000\\-0.1000&0.4000\\0.3000&0.1000\end{bmatrix}\qquad W_2^{(0)}=\begin{bmatrix}0.1000&-0.2000&0.3000\\0.2000&0.1000&-0.1000\end{bmatrix} $$

### Par cat → sleeps

$$ h=\text{fila cat de }W_1=(0.2000,\ -0.3000) $$
$$ u_1=0.2000\cdot0.1000+(-0.3000)\cdot0.2000=-0.0400 $$
$$ u_2=0.2000\cdot(-0.2000)+(-0.3000)\cdot0.1000=-0.0700 $$
$$ u_3=0.2000\cdot0.3000+(-0.3000)\cdot(-0.1000)=0.0900 $$
$$ e^{u}=(0.9608,\ 0.9324,\ 1.0942),\quad \textstyle\sum e^{u}=2.9874,\quad \hat y=\frac{e^u}{\sum e^u}=(0.3216,\ 0.3121,\ 0.3663) $$
$$ -\ln\hat y_{sleeps}=-\ln(0.3663)=\mathbf{1.0044} $$
$$ e=\hat y-t_{\text{onehot}}=(0.3216,\ 0.3121,\ 0.3663)-(0.0000,\ 0.0000,\ 1.0000)=(0.3216,\ 0.3121,\ -0.6337) $$
$$ (W_2e)_1=0.1000\cdot0.3216+(-0.2000)\cdot0.3121+0.3000\cdot(-0.6337)=-0.2204 $$
$$ (W_2e)_2=0.2000\cdot0.3216+0.1000\cdot0.3121+(-0.1000)\cdot(-0.6337)=0.1589 $$

### Par sleeps → cat

$$ h=\text{fila sleeps de }W_1=(0.3000,\ 0.1000) $$
$$ u_1=0.3000\cdot0.1000+0.1000\cdot0.2000=0.0500 $$
$$ u_2=0.3000\cdot(-0.2000)+0.1000\cdot0.1000=-0.0500 $$
$$ u_3=0.3000\cdot0.3000+0.1000\cdot(-0.1000)=0.0800 $$
$$ e^{u}=(1.0513,\ 0.9512,\ 1.0833),\quad \textstyle\sum e^{u}=3.0858,\quad \hat y=\frac{e^u}{\sum e^u}=(0.3407,\ 0.3083,\ 0.3511) $$
$$ -\ln\hat y_{cat}=-\ln(0.3407)=\mathbf{1.0768} $$
$$ e=\hat y-t_{\text{onehot}}=(0.3407,\ 0.3083,\ 0.3511)-(1.0000,\ 0.0000,\ 0.0000)=(-0.6593,\ 0.3083,\ 0.3511) $$
$$ (W_2e)_1=0.1000\cdot(-0.6593)+(-0.2000)\cdot0.3083+0.3000\cdot0.3511=-0.0223 $$
$$ (W_2e)_2=0.2000\cdot(-0.6593)+0.1000\cdot0.3083+(-0.1000)\cdot0.3511=-0.1361 $$

### Par dog → sleeps

$$ h=\text{fila dog de }W_1=(-0.1000,\ 0.4000) $$
$$ u_1=(-0.1000)\cdot0.1000+0.4000\cdot0.2000=0.0700 $$
$$ u_2=(-0.1000)\cdot(-0.2000)+0.4000\cdot0.1000=0.0600 $$
$$ u_3=(-0.1000)\cdot0.3000+0.4000\cdot(-0.1000)=-0.0700 $$
$$ e^{u}=(1.0725,\ 1.0618,\ 0.9324),\quad \textstyle\sum e^{u}=3.0667,\quad \hat y=\frac{e^u}{\sum e^u}=(0.3497,\ 0.3462,\ 0.3040) $$
$$ -\ln\hat y_{sleeps}=-\ln(0.3040)=\mathbf{1.1906} $$
$$ e=\hat y-t_{\text{onehot}}=(0.3497,\ 0.3462,\ 0.3040)-(0.0000,\ 0.0000,\ 1.0000)=(0.3497,\ 0.3462,\ -0.6960) $$
$$ (W_2e)_1=0.1000\cdot0.3497+(-0.2000)\cdot0.3462+0.3000\cdot(-0.6960)=-0.2431 $$
$$ (W_2e)_2=0.2000\cdot0.3497+0.1000\cdot0.3462+(-0.1000)\cdot(-0.6960)=0.1742 $$

### Par sleeps → dog

$$ h=\text{fila sleeps de }W_1=(0.3000,\ 0.1000) $$
$$ u_1=0.3000\cdot0.1000+0.1000\cdot0.2000=0.0500 $$
$$ u_2=0.3000\cdot(-0.2000)+0.1000\cdot0.1000=-0.0500 $$
$$ u_3=0.3000\cdot0.3000+0.1000\cdot(-0.1000)=0.0800 $$
$$ e^{u}=(1.0513,\ 0.9512,\ 1.0833),\quad \textstyle\sum e^{u}=3.0858,\quad \hat y=\frac{e^u}{\sum e^u}=(0.3407,\ 0.3083,\ 0.3511) $$
$$ -\ln\hat y_{dog}=-\ln(0.3083)=\mathbf{1.1768} $$
$$ e=\hat y-t_{\text{onehot}}=(0.3407,\ 0.3083,\ 0.3511)-(0.0000,\ 1.0000,\ 0.0000)=(0.3407,\ -0.6917,\ 0.3511) $$
$$ (W_2e)_1=0.1000\cdot0.3407+(-0.2000)\cdot(-0.6917)+0.3000\cdot0.3511=0.2777 $$
$$ (W_2e)_2=0.2000\cdot0.3407+0.1000\cdot(-0.6917)+(-0.1000)\cdot0.3511=-0.0361 $$
$$ L^{(0)}=\tfrac14(1.0044+1.0768+1.1906+1.1768)=\mathbf{1.1122} $$

### Gradientes

$$ \frac{\partial L}{\partial W_2}=\frac14\sum h^\top e=\begin{bmatrix}-0.0166&-0.0218&0.0384\\0.0029&0.0016&-0.0045\end{bmatrix} $$
Cada término $h^\top e$ es una matriz 2×3 (fila 1 = $h_1 e$, fila 2 = $h_2 e$):

$$ h^\top e\ (cat\to sleeps)=\begin{bmatrix}0.0643&0.0624&-0.1267\\-0.0965&-0.0936&0.1901\end{bmatrix} $$
$$ h^\top e\ (sleeps\to cat)=\begin{bmatrix}-0.1978&0.0925&0.1053\\-0.0659&0.0308&0.0351\end{bmatrix} $$
$$ h^\top e\ (dog\to sleeps)=\begin{bmatrix}-0.0350&-0.0346&0.0696\\0.1399&0.1385&-0.2784\end{bmatrix} $$
$$ h^\top e\ (sleeps\to dog)=\begin{bmatrix}0.1022&-0.2075&0.1053\\0.0341&-0.0692&0.0351\end{bmatrix} $$
$$ \frac{\partial L}{\partial W_1}\Big|_{cat}=\tfrac14 W_2e_{(cat\to sleeps)}=\tfrac14(-0.2204,\ 0.1589)=(-0.0551,\ 0.0397) $$
$$ \frac{\partial L}{\partial W_1}\Big|_{dog}=\tfrac14 W_2e_{(dog\to sleeps)}=\tfrac14(-0.2431,\ 0.1742)=(-0.0608,\ 0.0435) $$
$$ \frac{\partial L}{\partial W_1}\Big|_{sleeps}=\tfrac14\big(W_2e_{(sleeps\to cat)}+W_2e_{(sleeps\to dog)}\big)$$
$$ \quad=\tfrac14\big((-0.0223,\ -0.1361)+(0.2777,\ -0.0361)\big)=(0.0639,\ -0.0431) $$

### Actualización (simultánea, η = 4)

$$ W_1^{(1)}=W_1^{(0)}-4\,\frac{\partial L}{\partial W_1}=\begin{bmatrix}0.4204&-0.4589\\0.1431&0.2258\\0.0445&0.2723\end{bmatrix}\qquad W_2^{(1)}=W_2^{(0)}-4\,\frac{\partial L}{\partial W_2}=\begin{bmatrix}0.1662&-0.1128&0.1465\\0.1885&0.0935&-0.0819\end{bmatrix} $$


## Iteración k = 1

$$ W_1^{(1)}=\begin{bmatrix}0.4204&-0.4589\\0.1431&0.2258\\0.0445&0.2723\end{bmatrix}\qquad W_2^{(1)}=\begin{bmatrix}0.1662&-0.1128&0.1465\\0.1885&0.0935&-0.0819\end{bmatrix} $$

**Tabla 1 (k = 1)**, $L^{(1)}=1.0706$

| Par | $h$ | $u$ | $\hat y$ | $-\ln\hat y_t$ | $e$ | $W_2e$ |
|---|---|---|---|---|---|---|
| cat→sleeps | (0.4204, -0.4589) | (-0.0166, -0.0903, 0.0992) | (0.3277, 0.3044, 0.3679) | 0.9999 | (0.3277, 0.3044, -0.6321) | (-0.0725, 0.1420) |
| sleeps→cat | (0.0445, 0.2723) | (0.0587, 0.0204, -0.0158) | (0.3459, 0.3329, 0.3211) | 1.0615 | (-0.6541, 0.3329, 0.3211) | (-0.0992, -0.1185) |
| dog→sleeps | (0.1431, 0.2258) | (0.0663, 0.0050, 0.0025) | (0.3474, 0.3267, 0.3259) | 1.1212 | (0.3474, 0.3267, -0.6741) | (-0.0779, 0.1513) |
| sleeps→dog | (0.0445, 0.2723) | (0.0587, 0.0204, -0.0158) | (0.3459, 0.3329, 0.3211) | 1.0998 | (0.3459, -0.6671, 0.3211) | (0.1798, -0.0235) |

$$ \frac{\partial L}{\partial W_1}=\begin{bmatrix}-0.0181&0.0355\\-0.0195&0.0378\\0.0201&-0.0355\end{bmatrix},\qquad \frac{\partial L}{\partial W_2}=\begin{bmatrix}0.0434&0.0400&-0.0834\\-0.0390&-0.0392&0.0782\end{bmatrix} $$
$$ W_1^{(2)}=W_1^{(1)}-4\,\frac{\partial L}{\partial W_1}=\begin{bmatrix}0.4928&-0.6009\\0.2209&0.0746\\-0.0360&0.4142\end{bmatrix}\qquad W_2^{(2)}=W_2^{(1)}-4\,\frac{\partial L}{\partial W_2}=\begin{bmatrix}-0.0075&-0.2726&0.4801\\0.3443&0.2504&-0.3946\end{bmatrix} $$


## Iteración k = 2

$$ W_1^{(2)}=\begin{bmatrix}0.4928&-0.6009\\0.2209&0.0746\\-0.0360&0.4142\end{bmatrix}\qquad W_2^{(2)}=\begin{bmatrix}-0.0075&-0.2726&0.4801\\0.3443&0.2504&-0.3946\end{bmatrix} $$

**Tabla 1 (k = 2)**, $L^{(2)}=0.9335$

| Par | $h$ | $u$ | $\hat y$ | $-\ln\hat y_t$ | $e$ | $W_2e$ |
|---|---|---|---|---|---|---|
| cat→sleeps | (0.4928, -0.6009) | (-0.2106, -0.2848, 0.4737) | (0.2557, 0.2374, 0.5069) | 0.6794 | (0.2557, 0.2374, -0.4931) | (-0.3034, 0.3421) |
| sleeps→cat | (-0.0360, 0.4142) | (0.1429, 0.1135, -0.1808) | (0.3711, 0.3604, 0.2685) | 0.9912 | (-0.6289, 0.3604, 0.2685) | (0.0354, -0.2323) |
| dog→sleeps | (0.2209, 0.0746) | (0.0240, -0.0415, 0.0766) | (0.3344, 0.3132, 0.3524) | 1.0429 | (0.3344, 0.3132, -0.6476) | (-0.3987, 0.4491) |
| sleeps→dog | (-0.0360, 0.4142) | (0.1429, 0.1135, -0.1808) | (0.3711, 0.3604, 0.2685) | 1.0206 | (0.3711, -0.6396, 0.2685) | (0.3005, -0.1383) |

$$ \frac{\partial L}{\partial W_1}=\begin{bmatrix}-0.0758&0.0855\\-0.0997&0.1123\\0.0840&-0.0926\end{bmatrix},\qquad \frac{\partial L}{\partial W_2}=\begin{bmatrix}0.0523&0.0491&-0.1014\\-0.0589&-0.0587&0.1176\end{bmatrix} $$
$$ W_1^{(3)}=W_1^{(2)}-4\,\frac{\partial L}{\partial W_1}=\begin{bmatrix}0.7962&-0.9430\\0.6197&-0.3745\\-0.3719&0.7848\end{bmatrix}\qquad W_2^{(3)}=W_2^{(2)}-4\,\frac{\partial L}{\partial W_2}=\begin{bmatrix}-0.2167&-0.4688&0.8855\\0.5798&0.4853&-0.8651\end{bmatrix} $$


## Iteración k = 3

$$ W_1^{(3)}=\begin{bmatrix}0.7962&-0.9430\\0.6197&-0.3745\\-0.3719&0.7848\end{bmatrix}\qquad W_2^{(3)}=\begin{bmatrix}-0.2167&-0.4688&0.8855\\0.5798&0.4853&-0.8651\end{bmatrix} $$

**Tabla 1 (k = 3)**, $L^{(3)}=0.5531$

| Par | $h$ | $u$ | $\hat y$ | $-\ln\hat y_t$ | $e$ | $W_2e$ |
|---|---|---|---|---|---|---|
| cat→sleeps | (0.7962, -0.9430) | (-0.7192, -0.8309, 1.5208) | (0.0886, 0.0792, 0.8322) | 0.1837 | (0.0886, 0.0792, -0.1678) | (-0.2049, 0.2350) |
| sleeps→cat | (-0.3719, 0.7848) | (0.5356, 0.5552, -1.0082) | (0.4477, 0.4566, 0.0956) | 0.8035 | (-0.5523, 0.4566, 0.0956) | (-0.0098, -0.1813) |
| dog→sleeps | (0.6197, -0.3745) | (-0.3514, -0.4723, 0.8727) | (0.1891, 0.1676, 0.6433) | 0.4412 | (0.1891, 0.1676, -0.3567) | (-0.4354, 0.4996) |
| sleeps→dog | (-0.3719, 0.7848) | (0.5356, 0.5552, -1.0082) | (0.4477, 0.4566, 0.0956) | 0.7839 | (0.4477, -0.5434, 0.0956) | (0.2424, -0.0869) |

$$ \frac{\partial L}{\partial W_1}=\begin{bmatrix}-0.0512&0.0587\\-0.1089&0.1249\\0.0582&-0.0670\end{bmatrix},\qquad \frac{\partial L}{\partial W_2}=\begin{bmatrix}0.0567&0.0498&-0.1064\\-0.0591&-0.0514&0.1105\end{bmatrix} $$
$$ W_1^{(4)}=W_1^{(3)}-4\,\frac{\partial L}{\partial W_1}=\begin{bmatrix}1.0011&-1.1780\\1.0551&-0.8741\\-0.6045&1.0529\end{bmatrix}\qquad W_2^{(4)}=W_2^{(3)}-4\,\frac{\partial L}{\partial W_2}=\begin{bmatrix}-0.4433&-0.6680&1.3113\\0.8162&0.6909&-1.3070\end{bmatrix} $$


## Iteración k = 4

$$ W_1^{(4)}=\begin{bmatrix}1.0011&-1.1780\\1.0551&-0.8741\\-0.6045&1.0529\end{bmatrix}\qquad W_2^{(4)}=\begin{bmatrix}-0.4433&-0.6680&1.3113\\0.8162&0.6909&-1.3070\end{bmatrix} $$

**Tabla 1 (k = 4)**, $L^{(4)}=0.3737$

| Par | $h$ | $u$ | $\hat y$ | $-\ln\hat y_t$ | $e$ | $W_2e$ |
|---|---|---|---|---|---|---|
| cat→sleeps | (1.0011, -1.1780) | (-1.4052, -1.4826, 2.8524) | (0.0138, 0.0128, 0.9735) | 0.0269 | (0.0138, 0.0128, -0.0265) | (-0.0494, 0.0547) |
| sleeps→cat | (-0.6045, 1.0529) | (1.1273, 1.1313, -2.1689) | (0.4900, 0.4919, 0.0181) | 0.7134 | (-0.5100, 0.4919, 0.0181) | (-0.0787, -0.1001) |
| dog→sleeps | (1.0551, -0.8741) | (-1.1811, -1.3087, 2.5261) | (0.0235, 0.0207, 0.9559) | 0.0451 | (0.0235, 0.0207, -0.0441) | (-0.0820, 0.0911) |
| sleeps→dog | (-0.6045, 1.0529) | (1.1273, 1.1313, -2.1689) | (0.4900, 0.4919, 0.0181) | 0.7095 | (0.4900, -0.5081, 0.0181) | (0.1460, 0.0251) |

$$ \frac{\partial L}{\partial W_1}=\begin{bmatrix}-0.0124&0.0137\\-0.0205&0.0228\\0.0168&-0.0187\end{bmatrix},\qquad \frac{\partial L}{\partial W_2}=\begin{bmatrix}0.0127&0.0111&-0.0238\\-0.0145&-0.0125&0.0270\end{bmatrix} $$
$$ W_1^{(5)}=W_1^{(4)}-4\,\frac{\partial L}{\partial W_1}=\begin{bmatrix}1.0506&-1.2327\\1.1372&-0.9652\\-0.6718&1.1279\end{bmatrix}\qquad W_2^{(5)}=W_2^{(4)}-4\,\frac{\partial L}{\partial W_2}=\begin{bmatrix}-0.4940&-0.7124&1.4063\\0.8740&0.7410&-1.4151\end{bmatrix} $$


## Iteración k = 5

$$ W_1^{(5)}=\begin{bmatrix}1.0506&-1.2327\\1.1372&-0.9652\\-0.6718&1.1279\end{bmatrix}\qquad W_2^{(5)}=\begin{bmatrix}-0.4940&-0.7124&1.4063\\0.8740&0.7410&-1.4151\end{bmatrix} $$

**Tabla 1 (k = 5)**, $L^{(5)}=0.3616$

| Par | $h$ | $u$ | $\hat y$ | $-\ln\hat y_t$ | $e$ | $W_2e$ |
|---|---|---|---|---|---|---|
| cat→sleeps | (1.0506, -1.2327) | (-1.5964, -1.6618, 3.2218) | (0.0080, 0.0075, 0.9846) | 0.0155 | (0.0080, 0.0075, -0.0154) | (-0.0309, 0.0343) |
| sleeps→cat | (-0.6718, 1.1279) | (1.3177, 1.3144, -2.5409) | (0.4956, 0.4939, 0.0105) | 0.7020 | (-0.5044, 0.4939, 0.0105) | (-0.0880, -0.0896) |
| dog→sleeps | (1.1372, -0.9652) | (-1.4053, -1.5253, 2.9650) | (0.0124, 0.0110, 0.9767) | 0.0236 | (0.0124, 0.0110, -0.0233) | (-0.0467, 0.0519) |
| sleeps→dog | (-0.6718, 1.1279) | (1.3177, 1.3144, -2.5409) | (0.4956, 0.4939, 0.0105) | 0.7053 | (0.4956, -0.5061, 0.0105) | (0.1304, 0.0434) |

$$ \frac{\partial L}{\partial W_1}=\begin{bmatrix}-0.0077&0.0086\\-0.0117&0.0130\\0.0106&-0.0116\end{bmatrix},\qquad \frac{\partial L}{\partial W_2}=\begin{bmatrix}0.0071&0.0071&-0.0142\\-0.0079&-0.0084&0.0163\end{bmatrix} $$
$$ W_1^{(6)}=W_1^{(5)}-4\,\frac{\partial L}{\partial W_1}=\begin{bmatrix}1.0815&-1.2670\\1.1838&-1.0171\\-0.7142&1.1742\end{bmatrix}\qquad W_2^{(6)}=W_2^{(5)}-4\,\frac{\partial L}{\partial W_2}=\begin{bmatrix}-0.5223&-0.7408&1.4631\\0.9057&0.7744&-1.4801\end{bmatrix} $$


## Iteración k = 6

$$ W_1^{(6)}=\begin{bmatrix}1.0815&-1.2670\\1.1838&-1.0171\\-0.7142&1.1742\end{bmatrix}\qquad W_2^{(6)}=\begin{bmatrix}-0.5223&-0.7408&1.4631\\0.9057&0.7744&-1.4801\end{bmatrix} $$

$L^{(6)}=0.3569$


### Verificación con los parámetros finales (tarea 6)

$$ \hat y(\cdot\mid cat)=\text{softmax}((-1.7124,\ -1.7823,\ 3.4576))=(\text{cat},\text{dog},\text{sleeps})=(0.0056,\ 0.0052,\ 0.9891) $$
$$ \hat y(\cdot\mid dog)=\text{softmax}((-1.5395,\ -1.6646,\ 3.2375))=(\text{cat},\text{dog},\text{sleeps})=(0.0083,\ 0.0073,\ 0.9844) $$
$$ \hat y(\cdot\mid sleeps)=\text{softmax}((1.4365,\ 1.4384,\ -2.7829))=(\text{cat},\text{dog},\text{sleeps})=(0.4959,\ 0.4968,\ 0.0073) $$
$P(\text{sleeps}\mid\text{cat})$ y $P(\text{sleeps}\mid\text{dog})$ son cercanas a 1; $P(\text{cat}\mid\text{sleeps})\approx P(\text{dog}\mid\text{sleeps})\approx 0.5$. Se cumple.


## Tablas de entrega

### Tabla 2. Trayectoria de la pérdida y de los embeddings

| k | $L^{(k)}$ | $L^{(k)}-L_{min}$ | $W_{1,11}$ | $W_{1,12}$ | $W_{1,21}$ | $W_{1,22}$ | $W_{1,31}$ | $W_{1,32}$ | cos(cat,dog) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.1122 | 0.7656 | 0.2000 | -0.3000 | -0.1000 | 0.4000 | 0.3000 | 0.1000 | -0.9417 |
| 1 | 1.0706 | 0.7240 | 0.4204 | -0.4589 | 0.1431 | 0.2258 | 0.0445 | 0.2723 | -0.2614 |
| 2 | 0.9335 | 0.5870 | 0.4928 | -0.6009 | 0.2209 | 0.0746 | -0.0360 | 0.4142 | 0.3535 |
| 3 | 0.5531 | 0.2065 | 0.7962 | -0.9430 | 0.6197 | -0.3745 | -0.3719 | 0.7848 | 0.9473 |
| 4 | 0.3737 | 0.0272 | 1.0011 | -1.1780 | 1.0551 | -0.8741 | -0.6045 | 1.0529 | 0.9848 |
| 5 | 0.3616 | 0.0150 | 1.0506 | -1.2327 | 1.1372 | -0.9652 | -0.6718 | 1.1279 | 0.9870 |
| 6 | 0.3569 | 0.0103 | 1.0815 | -1.2670 | 1.1838 | -1.0171 | -0.7142 | 1.1742 | 0.9881 |

### Tabla 3. Iteración de convergencia por peso ($|\Delta^{(k)}_{ij}|<0.06$)

| Peso | cat 1 | cat 2 | dog 1 | dog 2 | sleeps 1 | sleeps 2 |
|---|---|---|---|---|---|---|
| $k^*_{ij}$ | 5 | 5 | 6 | 6 | 6 | 6 |

| k | $|\Delta|$ cat 1 | $|\Delta|$ cat 2 | $|\Delta|$ dog 1 | $|\Delta|$ dog 2 | $|\Delta|$ sleeps 1 | $|\Delta|$ sleeps 2 |
|---|---|---|---|---|---|---|
| 1 | 0.2204 | 0.1589 | 0.2431 | 0.1742 | 0.2555 | 0.1723 |
| 2 | 0.0725 | 0.1420 | 0.0779 | 0.1513 | 0.0805 | 0.1419 |
| 3 | 0.3034 | 0.3421 | 0.3987 | 0.4491 | 0.3359 | 0.3706 |
| 4 | 0.2049 | 0.2350 | 0.4354 | 0.4996 | 0.2327 | 0.2681 |
| 5 | 0.0494 | 0.0547 | 0.0820 | 0.0911 | 0.0673 | 0.0750 |
| 6 | 0.0309 | 0.0343 | 0.0467 | 0.0519 | 0.0424 | 0.0463 |

$K^*=\max k^*_{ij}=6$. Criterio global: $L^{(k)}-L_{min}<0.02$ se cumple por primera vez en $k=5$ (0.0150).

## Tarea 7. Interpretación

1. **¿Por qué cat y dog se acercan, aunque partan con coseno negativo?** El coseno pasa de −0.9417 en $k=0$ a 0.9881 en $k=6$. Las dos palabras reciben la misma señal: "predice sleeps". El gradiente de su fila es $\tfrac14 W_2e$, con un $e$ casi igual para ambas (las dos tienen el mismo contexto) y un $W_2$ compartido. Por eso las dos filas se mueven en la misma dirección hasta alinearse. Es la hipótesis distribucional: mismo contexto, embedding parecido.
2. **¿Por qué $L_{min}>0$?** Para sleeps, el contexto es cat la mitad de las veces y dog la otra mitad. Lo mejor que puede hacer el softmax es dar 0.5 a cada una, y entonces $-\ln 0.5=\ln2$ en esos dos pares no se puede eliminar. Esa entropía irreducible suma $\tfrac12\ln2=0.3466$.
   **¿Por qué el gradiente nunca se anula en cat y dog?** Su pérdida $-\ln\hat y_{sleeps}$ solo llega a 0 si $\hat y_{sleeps}=1$, y el softmax nunca da exactamente 1 (haría falta un logit infinito). Entonces $e=\hat y-t$ nunca es exactamente 0, y la fila sigue recibiendo un gradiente cada vez más pequeño.
3. **Con $V\approx10^5$, ¿qué paso es inviable y qué usa word2vec?** El softmax: para cada par hay que calcular $u$ y $e^{u_j}$ para las $10^5$ palabras y sumarlas para normalizar, y actualizar todas las columnas de $W_2$. word2vec lo reemplaza por *negative sampling* (compara la palabra de contexto real contra unas pocas palabras aleatorias, con sigmoides binarias) o por *softmax jerárquico* (un árbol binario, con costo $\log_2 V$).
