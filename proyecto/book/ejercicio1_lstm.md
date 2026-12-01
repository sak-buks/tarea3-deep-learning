# Ejercicio 1: LSTM entrenada con BPTT, paso a paso

Todo está redondeado a 4 decimales; los valores salen de un cálculo sin redondeos intermedios (el enunciado acepta ±0.002). Los números en **negrita** son los resultados de cada paso.

## Fórmulas

**Modelo**, para $n=1,2$:

$$ f_n=\sigma(u^f x_n+w^f h_{n-1}+b^f),\qquad i_n=\sigma(u^i x_n+w^i h_{n-1}+b^i) $$
$$ \tilde s_n=\tanh(u^s x_n+w^s h_{n-1}+b^s),\qquad o_n=\sigma(u^o x_n+w^o h_{n-1}+b^o) $$
$$ s_n=f_n\,s_{n-1}+i_n\,\tilde s_n,\qquad h_n=o_n\tanh(s_n) $$
$$ z=v\,h_2+c,\qquad \hat y=\sigma(z),\qquad L_{seq}=-\big[y\ln\hat y+(1-y)\ln(1-\hat y)\big],\qquad L=\tfrac12(L_A+L_B) $$

**Datos:** A = "great movie": $x_1=1.0,\ x_2=0.5,\ y=1$. B = "awful movie": $x_1=-1.0,\ x_2=0.5,\ y=0$. $h_0=0,\ s_0=0,\ \eta=3.0$.

**BPTT:**

$$ \delta_z=\hat y-y,\qquad \frac{\partial L}{\partial v}=\delta_z h_2,\qquad \frac{\partial L}{\partial c}=\delta_z,\qquad dh_2=\delta_z v $$
$$ do_n=dh_n\tanh(s_n),\qquad ds_n=dh_n\,o_n\,(1-\tanh^2 s_n)+f_{n+1}\,ds_{n+1}\quad(\text{en }n=2\text{ ese término es }0) $$
$$ df_n=ds_n\,s_{n-1},\qquad di_n=ds_n\,\tilde s_n,\qquad d\tilde s_n=ds_n\,i_n $$
$$ \delta^f_n=df_n f_n(1-f_n),\quad \delta^i_n=di_n i_n(1-i_n),\quad \delta^s_n=d\tilde s_n(1-\tilde s_n^2),\quad \delta^o_n=do_n o_n(1-o_n) $$
$$ dh_{n-1}=w^f\delta^f_n+w^i\delta^i_n+w^s\delta^s_n+w^o\delta^o_n $$
$$ \frac{\partial L}{\partial u^q}=\sum_{n=1}^{2}\delta^q_n x_n,\qquad \frac{\partial L}{\partial w^q}=\sum_{n=1}^{2}\delta^q_n h_{n-1},\qquad \frac{\partial L}{\partial b^q}=\sum_{n=1}^{2}\delta^q_n,\qquad \nabla L=\tfrac12(\nabla L_A+\nabla L_B) $$

Como $h_0=0$ y $s_0=0$: los $w$ solo reciben el término de $n=2$, y $\delta^f_1=0$.


## Iteración k = 0

### Parámetros $\theta^{(0)}$

| $u^{f}$ | $w^{f}$ | $b^{f}$ | $u^{i}$ | $w^{i}$ | $b^{i}$ | $u^{s}$ | $w^{s}$ | $b^{s}$ | $u^{o}$ | $w^{o}$ | $b^{o}$ | $v$ | $c$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.7000 | -0.2000 | 0.5000 | -0.2000 | 0.7000 | 0.9000 | -0.5000 | 0.9000 | 0.3000 | 0.1000 | -0.3000 | 0.8000 | -1.0000 | 0.8000 |

### Paso 1 (k = 0). Pasada hacia adelante


#### Secuencia A ($y=1$)


**n = 1:** $x_1=1.0000,\ h_0=0.0000,\ s_0=0.0000$

$$ f_1=\sigma\big(0.7000\cdot1.0000+(-0.2000)\cdot0.0000+0.5000\big)=\sigma(1.2000)=\mathbf{0.7685} $$
$$ i_1=\sigma\big(-0.2000\cdot1.0000+0.7000\cdot0.0000+0.9000\big)=\sigma(0.7000)=\mathbf{0.6682} $$
$$ \tilde s_1=\tanh\big(-0.5000\cdot1.0000+0.9000\cdot0.0000+0.3000\big)=\tanh(-0.2000)=\mathbf{-0.1974} $$
$$ o_1=\sigma\big(0.1000\cdot1.0000+(-0.3000)\cdot0.0000+0.8000\big)=\sigma(0.9000)=\mathbf{0.7109} $$
$$ s_1=f_1s_0+i_1\tilde s_1=0.7685\cdot0.0000+0.6682\cdot(-0.1974)=\mathbf{-0.1319} $$
$$ h_1=o_1\tanh(s_1)=0.7109\cdot\tanh(-0.1319)=0.7109\cdot(-0.1311)=\mathbf{-0.0932} $$

**n = 2:** $x_2=0.5000,\ h_1=-0.0932,\ s_1=-0.1319$

$$ f_2=\sigma\big(0.7000\cdot0.5000+(-0.2000)\cdot(-0.0932)+0.5000\big)=\sigma(0.8686)=\mathbf{0.7045} $$
$$ i_2=\sigma\big(-0.2000\cdot0.5000+0.7000\cdot(-0.0932)+0.9000\big)=\sigma(0.7347)=\mathbf{0.6758} $$
$$ \tilde s_2=\tanh\big(-0.5000\cdot0.5000+0.9000\cdot(-0.0932)+0.3000\big)=\tanh(-0.0339)=\mathbf{-0.0339} $$
$$ o_2=\sigma\big(0.1000\cdot0.5000+(-0.3000)\cdot(-0.0932)+0.8000\big)=\sigma(0.8780)=\mathbf{0.7064} $$
$$ s_2=f_2s_1+i_2\tilde s_2=0.7045\cdot(-0.1319)+0.6758\cdot(-0.0339)=\mathbf{-0.1158} $$
$$ h_2=o_2\tanh(s_2)=0.7064\cdot\tanh(-0.1158)=0.7064\cdot(-0.1153)=\mathbf{-0.0814} $$
$$ z_A=v\,h_2+c=-1.0000\cdot(-0.0814)+0.8000=\mathbf{0.8814} $$
$$ \hat y_A=\sigma(0.8814)=\mathbf{0.7071} $$
$$ L_A=-\ln\hat y_A=-\ln(0.7071)=\mathbf{0.3466} $$

#### Secuencia B ($y=0$)


**n = 1:** $x_1=-1.0000,\ h_0=0.0000,\ s_0=0.0000$

$$ f_1=\sigma\big(0.7000\cdot(-1.0000)+(-0.2000)\cdot0.0000+0.5000\big)=\sigma(-0.2000)=\mathbf{0.4502} $$
$$ i_1=\sigma\big(-0.2000\cdot(-1.0000)+0.7000\cdot0.0000+0.9000\big)=\sigma(1.1000)=\mathbf{0.7503} $$
$$ \tilde s_1=\tanh\big(-0.5000\cdot(-1.0000)+0.9000\cdot0.0000+0.3000\big)=\tanh(0.8000)=\mathbf{0.6640} $$
$$ o_1=\sigma\big(0.1000\cdot(-1.0000)+(-0.3000)\cdot0.0000+0.8000\big)=\sigma(0.7000)=\mathbf{0.6682} $$
$$ s_1=f_1s_0+i_1\tilde s_1=0.4502\cdot0.0000+0.7503\cdot0.6640=\mathbf{0.4982} $$
$$ h_1=o_1\tanh(s_1)=0.6682\cdot\tanh(0.4982)=0.6682\cdot0.4607=\mathbf{0.3078} $$

**n = 2:** $x_2=0.5000,\ h_1=0.3078,\ s_1=0.4982$

$$ f_2=\sigma\big(0.7000\cdot0.5000+(-0.2000)\cdot0.3078+0.5000\big)=\sigma(0.7884)=\mathbf{0.6875} $$
$$ i_2=\sigma\big(-0.2000\cdot0.5000+0.7000\cdot0.3078+0.9000\big)=\sigma(1.0155)=\mathbf{0.7341} $$
$$ \tilde s_2=\tanh\big(-0.5000\cdot0.5000+0.9000\cdot0.3078+0.3000\big)=\tanh(0.3271)=\mathbf{0.3159} $$
$$ o_2=\sigma\big(0.1000\cdot0.5000+(-0.3000)\cdot0.3078+0.8000\big)=\sigma(0.7576)=\mathbf{0.6808} $$
$$ s_2=f_2s_1+i_2\tilde s_2=0.6875\cdot0.4982+0.7341\cdot0.3159=\mathbf{0.5744} $$
$$ h_2=o_2\tanh(s_2)=0.6808\cdot\tanh(0.5744)=0.6808\cdot0.5186=\mathbf{0.3531} $$
$$ z_B=v\,h_2+c=-1.0000\cdot0.3531+0.8000=\mathbf{0.4469} $$
$$ \hat y_B=\sigma(0.4469)=\mathbf{0.6099} $$
$$ L_B=-\ln(1-\hat y_B)=-\ln(0.3901)=\mathbf{0.9414} $$
$$ L^{(0)}=\tfrac12(L_A+L_B)=\tfrac12(0.3466+0.9414)=\mathbf{0.6440} $$
- A: $\hat y_A=0.7071$ $>0.5$ → correcta
- B: $\hat y_B=0.6099$ $\ge 0.5$ → MAL clasificada
- Criterio: $L^{(0)}=0.6440$ $\ge 0.20$ → **NO** se cumple

### Paso 2 (k = 0). BPTT


#### Secuencia A

$$ \delta_z=\hat y-y=0.7071-1=\mathbf{-0.2929} $$
$$ \frac{\partial L}{\partial v}=\delta_z h_2=(-0.2929)\cdot(-0.0814)=\mathbf{0.0239},\qquad \frac{\partial L}{\partial c}=\delta_z=\mathbf{-0.2929} $$
$$ dh_2=\delta_z v=(-0.2929)\cdot(-1.0000)=\mathbf{0.2929} $$

**n = 2**

$$ do_2=dh_2\tanh(s_2)=0.2929\cdot(-0.1153)=\mathbf{-0.0338} $$
$$ ds_2=dh_2\,o_2\,(1-\tanh^2 s_2)+0=0.2929\cdot0.7064\cdot(1-0.0133)=\mathbf{0.2041} $$
$$ df_2=ds_2\,s_1=0.2041\cdot(-0.1319)=\mathbf{-0.0269} $$
$$ di_2=ds_2\,\tilde s_2=0.2041\cdot(-0.0339)=\mathbf{-0.0069} $$
$$ d\tilde s_2=ds_2\,i_2=0.2041\cdot0.6758=\mathbf{0.1380} $$
$$ \delta^f_2=df_2\,f_2(1-f_2)=(-0.0269)\cdot0.7045\cdot0.2955=\mathbf{-0.0056} $$
$$ \delta^i_2=di_2\,i_2(1-i_2)=(-0.0069)\cdot0.6758\cdot0.3242=\mathbf{-0.0015} $$
$$ \delta^s_2=d\tilde s_2\,(1-\tilde s_2^2)=0.1380\cdot0.9989=\mathbf{0.1378} $$
$$ \delta^o_2=do_2\,o_2(1-o_2)=(-0.0338)\cdot0.7064\cdot0.2936=\mathbf{-0.0070} $$
$$ dh_1=w^f\delta^f_2+w^i\delta^i_2+w^s\delta^s_2+w^o\delta^o_2 $$
$$ \quad=(-0.2000)\cdot(-0.0056)+0.7000\cdot(-0.0015)+0.9000\cdot0.1378+(-0.3000)\cdot(-0.0070)=\mathbf{0.1262} $$

**n = 1**

$$ do_1=dh_1\tanh(s_1)=0.1262\cdot(-0.1311)=\mathbf{-0.0165} $$
$$ ds_1=dh_1\,o_1\,(1-\tanh^2 s_1)+f_2\,ds_2=0.1262\cdot0.7109\cdot(1-0.0172)+0.7045\cdot0.2041=\mathbf{0.2320} $$
$$ df_1=ds_1\,s_0=0.2320\cdot0.0000=\mathbf{0.0000} $$
$$ di_1=ds_1\,\tilde s_1=0.2320\cdot(-0.1974)=\mathbf{-0.0458} $$
$$ d\tilde s_1=ds_1\,i_1=0.2320\cdot0.6682=\mathbf{0.1550} $$
$$ \delta^f_1=df_1\,f_1(1-f_1)=0.0000\cdot0.7685\cdot0.2315=\mathbf{0.0000} $$
$$ \delta^i_1=di_1\,i_1(1-i_1)=(-0.0458)\cdot0.6682\cdot0.3318=\mathbf{-0.0102} $$
$$ \delta^s_1=d\tilde s_1\,(1-\tilde s_1^2)=0.1550\cdot0.9610=\mathbf{0.1490} $$
$$ \delta^o_1=do_1\,o_1(1-o_1)=(-0.0165)\cdot0.7109\cdot0.2891=\mathbf{-0.0034} $$

**Gradientes de $L_A$** ($\delta^f_1=0$ porque $s_0=0$; los $w$ solo reciben $n=2$ porque $h_0=0$):

$$ \frac{\partial L}{\partial u^f}=0.0000\cdot1.0000+(-0.0056)\cdot0.5000=\mathbf{-0.0028} $$
$$ \frac{\partial L}{\partial w^f}=(-0.0056)\cdot(-0.0932)=\mathbf{0.0005},\qquad \frac{\partial L}{\partial b^f}=0.0000+(-0.0056)=\mathbf{-0.0056} $$
$$ \frac{\partial L}{\partial u^i}=(-0.0102)\cdot1.0000+(-0.0015)\cdot0.5000=\mathbf{-0.0109} $$
$$ \frac{\partial L}{\partial w^i}=(-0.0015)\cdot(-0.0932)=\mathbf{0.0001},\qquad \frac{\partial L}{\partial b^i}=(-0.0102)+(-0.0015)=\mathbf{-0.0117} $$
$$ \frac{\partial L}{\partial u^s}=0.1490\cdot1.0000+0.1378\cdot0.5000=\mathbf{0.2179} $$
$$ \frac{\partial L}{\partial w^s}=0.1378\cdot(-0.0932)=\mathbf{-0.0128},\qquad \frac{\partial L}{\partial b^s}=0.1490+0.1378=\mathbf{0.2868} $$
$$ \frac{\partial L}{\partial u^o}=(-0.0034)\cdot1.0000+(-0.0070)\cdot0.5000=\mathbf{-0.0069} $$
$$ \frac{\partial L}{\partial w^o}=(-0.0070)\cdot(-0.0932)=\mathbf{0.0007},\qquad \frac{\partial L}{\partial b^o}=(-0.0034)+(-0.0070)=\mathbf{-0.0104} $$

#### Secuencia B

$$ \delta_z=\hat y-y=0.6099-0=\mathbf{0.6099} $$
$$ \frac{\partial L}{\partial v}=\delta_z h_2=0.6099\cdot0.3531=\mathbf{0.2153},\qquad \frac{\partial L}{\partial c}=\delta_z=\mathbf{0.6099} $$
$$ dh_2=\delta_z v=0.6099\cdot(-1.0000)=\mathbf{-0.6099} $$

**n = 2**

$$ do_2=dh_2\tanh(s_2)=(-0.6099)\cdot0.5186=\mathbf{-0.3163} $$
$$ ds_2=dh_2\,o_2\,(1-\tanh^2 s_2)+0=(-0.6099)\cdot0.6808\cdot(1-0.2689)=\mathbf{-0.3036} $$
$$ df_2=ds_2\,s_1=(-0.3036)\cdot0.4982=\mathbf{-0.1512} $$
$$ di_2=ds_2\,\tilde s_2=(-0.3036)\cdot0.3159=\mathbf{-0.0959} $$
$$ d\tilde s_2=ds_2\,i_2=(-0.3036)\cdot0.7341=\mathbf{-0.2229} $$
$$ \delta^f_2=df_2\,f_2(1-f_2)=(-0.1512)\cdot0.6875\cdot0.3125=\mathbf{-0.0325} $$
$$ \delta^i_2=di_2\,i_2(1-i_2)=(-0.0959)\cdot0.7341\cdot0.2659=\mathbf{-0.0187} $$
$$ \delta^s_2=d\tilde s_2\,(1-\tilde s_2^2)=(-0.2229)\cdot0.9002=\mathbf{-0.2006} $$
$$ \delta^o_2=do_2\,o_2(1-o_2)=(-0.3163)\cdot0.6808\cdot0.3192=\mathbf{-0.0687} $$
$$ dh_1=w^f\delta^f_2+w^i\delta^i_2+w^s\delta^s_2+w^o\delta^o_2 $$
$$ \quad=(-0.2000)\cdot(-0.0325)+0.7000\cdot(-0.0187)+0.9000\cdot(-0.2006)+(-0.3000)\cdot(-0.0687)=\mathbf{-0.1665} $$

**n = 1**

$$ do_1=dh_1\tanh(s_1)=(-0.1665)\cdot0.4607=\mathbf{-0.0767} $$
$$ ds_1=dh_1\,o_1\,(1-\tanh^2 s_1)+f_2\,ds_2=(-0.1665)\cdot0.6682\cdot(1-0.2122)+0.6875\cdot(-0.3036)=\mathbf{-0.2964} $$
$$ df_1=ds_1\,s_0=(-0.2964)\cdot0.0000=\mathbf{-0.0000} $$
$$ di_1=ds_1\,\tilde s_1=(-0.2964)\cdot0.6640=\mathbf{-0.1968} $$
$$ d\tilde s_1=ds_1\,i_1=(-0.2964)\cdot0.7503=\mathbf{-0.2224} $$
$$ \delta^f_1=df_1\,f_1(1-f_1)=-0.0000\cdot0.4502\cdot0.5498=\mathbf{-0.0000} $$
$$ \delta^i_1=di_1\,i_1(1-i_1)=(-0.1968)\cdot0.7503\cdot0.2497=\mathbf{-0.0369} $$
$$ \delta^s_1=d\tilde s_1\,(1-\tilde s_1^2)=(-0.2224)\cdot0.5591=\mathbf{-0.1243} $$
$$ \delta^o_1=do_1\,o_1(1-o_1)=(-0.0767)\cdot0.6682\cdot0.3318=\mathbf{-0.0170} $$

**Gradientes de $L_B$** ($\delta^f_1=0$ porque $s_0=0$; los $w$ solo reciben $n=2$ porque $h_0=0$):

$$ \frac{\partial L}{\partial u^f}=-0.0000\cdot(-1.0000)+(-0.0325)\cdot0.5000=\mathbf{-0.0162} $$
$$ \frac{\partial L}{\partial w^f}=(-0.0325)\cdot0.3078=\mathbf{-0.0100},\qquad \frac{\partial L}{\partial b^f}=-0.0000+(-0.0325)=\mathbf{-0.0325} $$
$$ \frac{\partial L}{\partial u^i}=(-0.0369)\cdot(-1.0000)+(-0.0187)\cdot0.5000=\mathbf{0.0275} $$
$$ \frac{\partial L}{\partial w^i}=(-0.0187)\cdot0.3078=\mathbf{-0.0058},\qquad \frac{\partial L}{\partial b^i}=(-0.0369)+(-0.0187)=\mathbf{-0.0556} $$
$$ \frac{\partial L}{\partial u^s}=(-0.1243)\cdot(-1.0000)+(-0.2006)\cdot0.5000=\mathbf{0.0240} $$
$$ \frac{\partial L}{\partial w^s}=(-0.2006)\cdot0.3078=\mathbf{-0.0618},\qquad \frac{\partial L}{\partial b^s}=(-0.1243)+(-0.2006)=\mathbf{-0.3249} $$
$$ \frac{\partial L}{\partial u^o}=(-0.0170)\cdot(-1.0000)+(-0.0687)\cdot0.5000=\mathbf{-0.0174} $$
$$ \frac{\partial L}{\partial w^o}=(-0.0687)\cdot0.3078=\mathbf{-0.0212},\qquad \frac{\partial L}{\partial b^o}=(-0.0170)+(-0.0687)=\mathbf{-0.0857} $$

### Paso 3 (k = 0). Gradiente promedio y actualización $\theta^{(1)}=\theta^{(0)}-3.0\,\nabla L$

| Parámetro | $\partial L_A$ | $\partial L_B$ | $\nabla L=\tfrac12(A+B)$ | $\theta^{(0)}$ | $\theta^{(1)}$ |
|---|---|---|---|---|---|
| $u^{f}$ | -0.0028 | -0.0162 | -0.0095 | 0.7000 | 0.7286 |
| $w^{f}$ | 0.0005 | -0.0100 | -0.0047 | -0.2000 | -0.1858 |
| $b^{f}$ | -0.0056 | -0.0325 | -0.0190 | 0.5000 | 0.5571 |
| $u^{i}$ | -0.0109 | 0.0275 | 0.0083 | -0.2000 | -0.2249 |
| $w^{i}$ | 0.0001 | -0.0058 | -0.0028 | 0.7000 | 0.7084 |
| $b^{i}$ | -0.0117 | -0.0556 | -0.0336 | 0.9000 | 1.0009 |
| $u^{s}$ | 0.2179 | 0.0240 | 0.1209 | -0.5000 | -0.8628 |
| $w^{s}$ | -0.0128 | -0.0618 | -0.0373 | 0.9000 | 1.0119 |
| $b^{s}$ | 0.2868 | -0.3249 | -0.0191 | 0.3000 | 0.3572 |
| $u^{o}$ | -0.0069 | -0.0174 | -0.0121 | 0.1000 | 0.1364 |
| $w^{o}$ | 0.0007 | -0.0212 | -0.0103 | -0.3000 | -0.2692 |
| $b^{o}$ | -0.0104 | -0.0857 | -0.0481 | 0.8000 | 0.9442 |
| $v$ | 0.0239 | 0.2153 | 0.1196 | -1.0000 | -1.3588 |
| $c$ | -0.2929 | 0.6099 | 0.1585 | 0.8000 | 0.3245 |


## Iteración k = 1

### Parámetros $\theta^{(1)}$

| $u^{f}$ | $w^{f}$ | $b^{f}$ | $u^{i}$ | $w^{i}$ | $b^{i}$ | $u^{s}$ | $w^{s}$ | $b^{s}$ | $u^{o}$ | $w^{o}$ | $b^{o}$ | $v$ | $c$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.7286 | -0.1858 | 0.5571 | -0.2249 | 0.7084 | 1.0009 | -0.8628 | 1.0119 | 0.3572 | 0.1364 | -0.2692 | 0.9442 | -1.3588 | 0.3245 |

### Paso 1 (k = 1). Pasada hacia adelante


#### Secuencia A ($y=1$)


**n = 1:** $x_1=1.0000,\ h_0=0.0000,\ s_0=0.0000$

$$ f_1=\sigma\big(0.7286\cdot1.0000+(-0.1858)\cdot0.0000+0.5571\big)=\sigma(1.2857)=\mathbf{0.7834} $$
$$ i_1=\sigma\big(-0.2249\cdot1.0000+0.7084\cdot0.0000+1.0009\big)=\sigma(0.7760)=\mathbf{0.6848} $$
$$ \tilde s_1=\tanh\big(-0.8628\cdot1.0000+1.0119\cdot0.0000+0.3572\big)=\tanh(-0.5056)=\mathbf{-0.4665} $$
$$ o_1=\sigma\big(0.1364\cdot1.0000+(-0.2692)\cdot0.0000+0.9442\big)=\sigma(1.0806)=\mathbf{0.7466} $$
$$ s_1=f_1s_0+i_1\tilde s_1=0.7834\cdot0.0000+0.6848\cdot(-0.4665)=\mathbf{-0.3195} $$
$$ h_1=o_1\tanh(s_1)=0.7466\cdot\tanh(-0.3195)=0.7466\cdot(-0.3090)=\mathbf{-0.2307} $$

**n = 2:** $x_2=0.5000,\ h_1=-0.2307,\ s_1=-0.3195$

$$ f_2=\sigma\big(0.7286\cdot0.5000+(-0.1858)\cdot(-0.2307)+0.5571\big)=\sigma(0.9643)=\mathbf{0.7240} $$
$$ i_2=\sigma\big(-0.2249\cdot0.5000+0.7084\cdot(-0.2307)+1.0009\big)=\sigma(0.7250)=\mathbf{0.6737} $$
$$ \tilde s_2=\tanh\big(-0.8628\cdot0.5000+1.0119\cdot(-0.2307)+0.3572\big)=\tanh(-0.3076)=\mathbf{-0.2983} $$
$$ o_2=\sigma\big(0.1364\cdot0.5000+(-0.2692)\cdot(-0.2307)+0.9442\big)=\sigma(1.0745)=\mathbf{0.7455} $$
$$ s_2=f_2s_1+i_2\tilde s_2=0.7240\cdot(-0.3195)+0.6737\cdot(-0.2983)=\mathbf{-0.4322} $$
$$ h_2=o_2\tanh(s_2)=0.7455\cdot\tanh(-0.4322)=0.7455\cdot(-0.4072)=\mathbf{-0.3035} $$
$$ z_A=v\,h_2+c=-1.3588\cdot(-0.3035)+0.3245=\mathbf{0.7369} $$
$$ \hat y_A=\sigma(0.7369)=\mathbf{0.6763} $$
$$ L_A=-\ln\hat y_A=-\ln(0.6763)=\mathbf{0.3911} $$

#### Secuencia B ($y=0$)


**n = 1:** $x_1=-1.0000,\ h_0=0.0000,\ s_0=0.0000$

$$ f_1=\sigma\big(0.7286\cdot(-1.0000)+(-0.1858)\cdot0.0000+0.5571\big)=\sigma(-0.1714)=\mathbf{0.4572} $$
$$ i_1=\sigma\big(-0.2249\cdot(-1.0000)+0.7084\cdot0.0000+1.0009\big)=\sigma(1.2258)=\mathbf{0.7731} $$
$$ \tilde s_1=\tanh\big(-0.8628\cdot(-1.0000)+1.0119\cdot0.0000+0.3572\big)=\tanh(1.2200)=\mathbf{0.8397} $$
$$ o_1=\sigma\big(0.1364\cdot(-1.0000)+(-0.2692)\cdot0.0000+0.9442\big)=\sigma(0.8078)=\mathbf{0.6916} $$
$$ s_1=f_1s_0+i_1\tilde s_1=0.4572\cdot0.0000+0.7731\cdot0.8397=\mathbf{0.6491} $$
$$ h_1=o_1\tanh(s_1)=0.6916\cdot\tanh(0.6491)=0.6916\cdot0.5711=\mathbf{0.3950} $$

**n = 2:** $x_2=0.5000,\ h_1=0.3950,\ s_1=0.6491$

$$ f_2=\sigma\big(0.7286\cdot0.5000+(-0.1858)\cdot0.3950+0.5571\big)=\sigma(0.8481)=\mathbf{0.7002} $$
$$ i_2=\sigma\big(-0.2249\cdot0.5000+0.7084\cdot0.3950+1.0009\big)=\sigma(1.1683)=\mathbf{0.7628} $$
$$ \tilde s_2=\tanh\big(-0.8628\cdot0.5000+1.0119\cdot0.3950+0.3572\big)=\tanh(0.3255)=\mathbf{0.3145} $$
$$ o_2=\sigma\big(0.1364\cdot0.5000+(-0.2692)\cdot0.3950+0.9442\big)=\sigma(0.9061)=\mathbf{0.7122} $$
$$ s_2=f_2s_1+i_2\tilde s_2=0.7002\cdot0.6491+0.7628\cdot0.3145=\mathbf{0.6944} $$
$$ h_2=o_2\tanh(s_2)=0.7122\cdot\tanh(0.6944)=0.7122\cdot0.6008=\mathbf{0.4279} $$
$$ z_B=v\,h_2+c=-1.3588\cdot0.4279+0.3245=\mathbf{-0.2570} $$
$$ \hat y_B=\sigma(-0.2570)=\mathbf{0.4361} $$
$$ L_B=-\ln(1-\hat y_B)=-\ln(0.5639)=\mathbf{0.5729} $$
$$ L^{(1)}=\tfrac12(L_A+L_B)=\tfrac12(0.3911+0.5729)=\mathbf{0.4820} $$
- A: $\hat y_A=0.6763$ $>0.5$ → correcta
- B: $\hat y_B=0.4361$ $<0.5$ → correcta
- Criterio: $L^{(1)}=0.4820$ $\ge 0.20$ → **NO** se cumple

### Paso 2 (k = 1). BPTT


#### Secuencia A

$$ \delta_z=\hat y-y=0.6763-1=\mathbf{-0.3237} $$
$$ \frac{\partial L}{\partial v}=\delta_z h_2=(-0.3237)\cdot(-0.3035)=\mathbf{0.0982},\qquad \frac{\partial L}{\partial c}=\delta_z=\mathbf{-0.3237} $$
$$ dh_2=\delta_z v=(-0.3237)\cdot(-1.3588)=\mathbf{0.4398} $$

**n = 2**

$$ do_2=dh_2\tanh(s_2)=0.4398\cdot(-0.4072)=\mathbf{-0.1791} $$
$$ ds_2=dh_2\,o_2\,(1-\tanh^2 s_2)+0=0.4398\cdot0.7455\cdot(1-0.1658)=\mathbf{0.2735} $$
$$ df_2=ds_2\,s_1=0.2735\cdot(-0.3195)=\mathbf{-0.0874} $$
$$ di_2=ds_2\,\tilde s_2=0.2735\cdot(-0.2983)=\mathbf{-0.0816} $$
$$ d\tilde s_2=ds_2\,i_2=0.2735\cdot0.6737=\mathbf{0.1843} $$
$$ \delta^f_2=df_2\,f_2(1-f_2)=(-0.0874)\cdot0.7240\cdot0.2760=\mathbf{-0.0175} $$
$$ \delta^i_2=di_2\,i_2(1-i_2)=(-0.0816)\cdot0.6737\cdot0.3263=\mathbf{-0.0179} $$
$$ \delta^s_2=d\tilde s_2\,(1-\tilde s_2^2)=0.1843\cdot0.9110=\mathbf{0.1679} $$
$$ \delta^o_2=do_2\,o_2(1-o_2)=(-0.1791)\cdot0.7455\cdot0.2545=\mathbf{-0.0340} $$
$$ dh_1=w^f\delta^f_2+w^i\delta^i_2+w^s\delta^s_2+w^o\delta^o_2 $$
$$ \quad=(-0.1858)\cdot(-0.0175)+0.7084\cdot(-0.0179)+1.0119\cdot0.1679+(-0.2692)\cdot(-0.0340)=\mathbf{0.1696} $$

**n = 1**

$$ do_1=dh_1\tanh(s_1)=0.1696\cdot(-0.3090)=\mathbf{-0.0524} $$
$$ ds_1=dh_1\,o_1\,(1-\tanh^2 s_1)+f_2\,ds_2=0.1696\cdot0.7466\cdot(1-0.0955)+0.7240\cdot0.2735=\mathbf{0.3125} $$
$$ df_1=ds_1\,s_0=0.3125\cdot0.0000=\mathbf{0.0000} $$
$$ di_1=ds_1\,\tilde s_1=0.3125\cdot(-0.4665)=\mathbf{-0.1458} $$
$$ d\tilde s_1=ds_1\,i_1=0.3125\cdot0.6848=\mathbf{0.2140} $$
$$ \delta^f_1=df_1\,f_1(1-f_1)=0.0000\cdot0.7834\cdot0.2166=\mathbf{0.0000} $$
$$ \delta^i_1=di_1\,i_1(1-i_1)=(-0.1458)\cdot0.6848\cdot0.3152=\mathbf{-0.0315} $$
$$ \delta^s_1=d\tilde s_1\,(1-\tilde s_1^2)=0.2140\cdot0.7824=\mathbf{0.1674} $$
$$ \delta^o_1=do_1\,o_1(1-o_1)=(-0.0524)\cdot0.7466\cdot0.2534=\mathbf{-0.0099} $$

**Gradientes de $L_A$** ($\delta^f_1=0$ porque $s_0=0$; los $w$ solo reciben $n=2$ porque $h_0=0$):

$$ \frac{\partial L}{\partial u^f}=0.0000\cdot1.0000+(-0.0175)\cdot0.5000=\mathbf{-0.0087} $$
$$ \frac{\partial L}{\partial w^f}=(-0.0175)\cdot(-0.2307)=\mathbf{0.0040},\qquad \frac{\partial L}{\partial b^f}=0.0000+(-0.0175)=\mathbf{-0.0175} $$
$$ \frac{\partial L}{\partial u^i}=(-0.0315)\cdot1.0000+(-0.0179)\cdot0.5000=\mathbf{-0.0404} $$
$$ \frac{\partial L}{\partial w^i}=(-0.0179)\cdot(-0.2307)=\mathbf{0.0041},\qquad \frac{\partial L}{\partial b^i}=(-0.0315)+(-0.0179)=\mathbf{-0.0494} $$
$$ \frac{\partial L}{\partial u^s}=0.1674\cdot1.0000+0.1679\cdot0.5000=\mathbf{0.2514} $$
$$ \frac{\partial L}{\partial w^s}=0.1679\cdot(-0.2307)=\mathbf{-0.0387},\qquad \frac{\partial L}{\partial b^s}=0.1674+0.1679=\mathbf{0.3353} $$
$$ \frac{\partial L}{\partial u^o}=(-0.0099)\cdot1.0000+(-0.0340)\cdot0.5000=\mathbf{-0.0269} $$
$$ \frac{\partial L}{\partial w^o}=(-0.0340)\cdot(-0.2307)=\mathbf{0.0078},\qquad \frac{\partial L}{\partial b^o}=(-0.0099)+(-0.0340)=\mathbf{-0.0439} $$

#### Secuencia B

$$ \delta_z=\hat y-y=0.4361-0=\mathbf{0.4361} $$
$$ \frac{\partial L}{\partial v}=\delta_z h_2=0.4361\cdot0.4279=\mathbf{0.1866},\qquad \frac{\partial L}{\partial c}=\delta_z=\mathbf{0.4361} $$
$$ dh_2=\delta_z v=0.4361\cdot(-1.3588)=\mathbf{-0.5926} $$

**n = 2**

$$ do_2=dh_2\tanh(s_2)=(-0.5926)\cdot0.6008=\mathbf{-0.3560} $$
$$ ds_2=dh_2\,o_2\,(1-\tanh^2 s_2)+0=(-0.5926)\cdot0.7122\cdot(1-0.3610)=\mathbf{-0.2697} $$
$$ df_2=ds_2\,s_1=(-0.2697)\cdot0.6491=\mathbf{-0.1751} $$
$$ di_2=ds_2\,\tilde s_2=(-0.2697)\cdot0.3145=\mathbf{-0.0848} $$
$$ d\tilde s_2=ds_2\,i_2=(-0.2697)\cdot0.7628=\mathbf{-0.2057} $$
$$ \delta^f_2=df_2\,f_2(1-f_2)=(-0.1751)\cdot0.7002\cdot0.2998=\mathbf{-0.0368} $$
$$ \delta^i_2=di_2\,i_2(1-i_2)=(-0.0848)\cdot0.7628\cdot0.2372=\mathbf{-0.0153} $$
$$ \delta^s_2=d\tilde s_2\,(1-\tilde s_2^2)=(-0.2057)\cdot0.9011=\mathbf{-0.1854} $$
$$ \delta^o_2=do_2\,o_2(1-o_2)=(-0.3560)\cdot0.7122\cdot0.2878=\mathbf{-0.0730} $$
$$ dh_1=w^f\delta^f_2+w^i\delta^i_2+w^s\delta^s_2+w^o\delta^o_2 $$
$$ \quad=(-0.1858)\cdot(-0.0368)+0.7084\cdot(-0.0153)+1.0119\cdot(-0.1854)+(-0.2692)\cdot(-0.0730)=\mathbf{-0.1720} $$

**n = 1**

$$ do_1=dh_1\tanh(s_1)=(-0.1720)\cdot0.5711=\mathbf{-0.0982} $$
$$ ds_1=dh_1\,o_1\,(1-\tanh^2 s_1)+f_2\,ds_2=(-0.1720)\cdot0.6916\cdot(1-0.3261)+0.7002\cdot(-0.2697)=\mathbf{-0.2690} $$
$$ df_1=ds_1\,s_0=(-0.2690)\cdot0.0000=\mathbf{-0.0000} $$
$$ di_1=ds_1\,\tilde s_1=(-0.2690)\cdot0.8397=\mathbf{-0.2259} $$
$$ d\tilde s_1=ds_1\,i_1=(-0.2690)\cdot0.7731=\mathbf{-0.2079} $$
$$ \delta^f_1=df_1\,f_1(1-f_1)=-0.0000\cdot0.4572\cdot0.5428=\mathbf{-0.0000} $$
$$ \delta^i_1=di_1\,i_1(1-i_1)=(-0.2259)\cdot0.7731\cdot0.2269=\mathbf{-0.0396} $$
$$ \delta^s_1=d\tilde s_1\,(1-\tilde s_1^2)=(-0.2079)\cdot0.2950=\mathbf{-0.0613} $$
$$ \delta^o_1=do_1\,o_1(1-o_1)=(-0.0982)\cdot0.6916\cdot0.3084=\mathbf{-0.0209} $$

**Gradientes de $L_B$** ($\delta^f_1=0$ porque $s_0=0$; los $w$ solo reciben $n=2$ porque $h_0=0$):

$$ \frac{\partial L}{\partial u^f}=-0.0000\cdot(-1.0000)+(-0.0368)\cdot0.5000=\mathbf{-0.0184} $$
$$ \frac{\partial L}{\partial w^f}=(-0.0368)\cdot0.3950=\mathbf{-0.0145},\qquad \frac{\partial L}{\partial b^f}=-0.0000+(-0.0368)=\mathbf{-0.0368} $$
$$ \frac{\partial L}{\partial u^i}=(-0.0396)\cdot(-1.0000)+(-0.0153)\cdot0.5000=\mathbf{0.0319} $$
$$ \frac{\partial L}{\partial w^i}=(-0.0153)\cdot0.3950=\mathbf{-0.0061},\qquad \frac{\partial L}{\partial b^i}=(-0.0396)+(-0.0153)=\mathbf{-0.0550} $$
$$ \frac{\partial L}{\partial u^s}=(-0.0613)\cdot(-1.0000)+(-0.1854)\cdot0.5000=\mathbf{-0.0314} $$
$$ \frac{\partial L}{\partial w^s}=(-0.1854)\cdot0.3950=\mathbf{-0.0732},\qquad \frac{\partial L}{\partial b^s}=(-0.0613)+(-0.1854)=\mathbf{-0.2467} $$
$$ \frac{\partial L}{\partial u^o}=(-0.0209)\cdot(-1.0000)+(-0.0730)\cdot0.5000=\mathbf{-0.0155} $$
$$ \frac{\partial L}{\partial w^o}=(-0.0730)\cdot0.3950=\mathbf{-0.0288},\qquad \frac{\partial L}{\partial b^o}=(-0.0209)+(-0.0730)=\mathbf{-0.0939} $$

### Paso 3 (k = 1). Gradiente promedio y actualización $\theta^{(2)}=\theta^{(1)}-3.0\,\nabla L$

| Parámetro | $\partial L_A$ | $\partial L_B$ | $\nabla L=\tfrac12(A+B)$ | $\theta^{(1)}$ | $\theta^{(2)}$ |
|---|---|---|---|---|---|
| $u^{f}$ | -0.0087 | -0.0184 | -0.0136 | 0.7286 | 0.7692 |
| $w^{f}$ | 0.0040 | -0.0145 | -0.0052 | -0.1858 | -0.1700 |
| $b^{f}$ | -0.0175 | -0.0368 | -0.0271 | 0.5571 | 0.6385 |
| $u^{i}$ | -0.0404 | 0.0319 | -0.0042 | -0.2249 | -0.2122 |
| $w^{i}$ | 0.0041 | -0.0061 | -0.0010 | 0.7084 | 0.7113 |
| $b^{i}$ | -0.0494 | -0.0550 | -0.0522 | 1.0009 | 1.1574 |
| $u^{s}$ | 0.2514 | -0.0314 | 0.1100 | -0.8628 | -1.1928 |
| $w^{s}$ | -0.0387 | -0.0732 | -0.0560 | 1.0119 | 1.1798 |
| $b^{s}$ | 0.3353 | -0.2467 | 0.0443 | 0.3572 | 0.2243 |
| $u^{o}$ | -0.0269 | -0.0155 | -0.0212 | 0.1364 | 0.2000 |
| $w^{o}$ | 0.0078 | -0.0288 | -0.0105 | -0.2692 | -0.2378 |
| $b^{o}$ | -0.0439 | -0.0939 | -0.0689 | 0.9442 | 1.1509 |
| $v$ | 0.0982 | 0.1866 | 0.1424 | -1.3588 | -1.7861 |
| $c$ | -0.3237 | 0.4361 | 0.0562 | 0.3245 | 0.1558 |


## Iteración k = 2

### Parámetros $\theta^{(2)}$

| $u^{f}$ | $w^{f}$ | $b^{f}$ | $u^{i}$ | $w^{i}$ | $b^{i}$ | $u^{s}$ | $w^{s}$ | $b^{s}$ | $u^{o}$ | $w^{o}$ | $b^{o}$ | $v$ | $c$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.7692 | -0.1700 | 0.6385 | -0.2122 | 0.7113 | 1.1574 | -1.1928 | 1.1798 | 0.2243 | 0.2000 | -0.2378 | 1.1509 | -1.7861 | 0.1558 |

### Paso 1 (k = 2). Pasada hacia adelante


#### Secuencia A ($y=1$)


**n = 1:** $x_1=1.0000,\ h_0=0.0000,\ s_0=0.0000$

$$ f_1=\sigma\big(0.7692\cdot1.0000+(-0.1700)\cdot0.0000+0.6385\big)=\sigma(1.4077)=\mathbf{0.8034} $$
$$ i_1=\sigma\big(-0.2122\cdot1.0000+0.7113\cdot0.0000+1.1574\big)=\sigma(0.9453)=\mathbf{0.7202} $$
$$ \tilde s_1=\tanh\big(-1.1928\cdot1.0000+1.1798\cdot0.0000+0.2243\big)=\tanh(-0.9685)=\mathbf{-0.7480} $$
$$ o_1=\sigma\big(0.2000\cdot1.0000+(-0.2378)\cdot0.0000+1.1509\big)=\sigma(1.3510)=\mathbf{0.7943} $$
$$ s_1=f_1s_0+i_1\tilde s_1=0.8034\cdot0.0000+0.7202\cdot(-0.7480)=\mathbf{-0.5387} $$
$$ h_1=o_1\tanh(s_1)=0.7943\cdot\tanh(-0.5387)=0.7943\cdot(-0.4920)=\mathbf{-0.3908} $$

**n = 2:** $x_2=0.5000,\ h_1=-0.3908,\ s_1=-0.5387$

$$ f_2=\sigma\big(0.7692\cdot0.5000+(-0.1700)\cdot(-0.3908)+0.6385\big)=\sigma(1.0895)=\mathbf{0.7483} $$
$$ i_2=\sigma\big(-0.2122\cdot0.5000+0.7113\cdot(-0.3908)+1.1574\big)=\sigma(0.7734)=\mathbf{0.6842} $$
$$ \tilde s_2=\tanh\big(-1.1928\cdot0.5000+1.1798\cdot(-0.3908)+0.2243\big)=\tanh(-0.8332)=\mathbf{-0.6822} $$
$$ o_2=\sigma\big(0.2000\cdot0.5000+(-0.2378)\cdot(-0.3908)+1.1509\big)=\sigma(1.3439)=\mathbf{0.7931} $$
$$ s_2=f_2s_1+i_2\tilde s_2=0.7483\cdot(-0.5387)+0.6842\cdot(-0.6822)=\mathbf{-0.8699} $$
$$ h_2=o_2\tanh(s_2)=0.7931\cdot\tanh(-0.8699)=0.7931\cdot(-0.7013)=\mathbf{-0.5562} $$
$$ z_A=v\,h_2+c=-1.7861\cdot(-0.5562)+0.1558=\mathbf{1.1493} $$
$$ \hat y_A=\sigma(1.1493)=\mathbf{0.7594} $$
$$ L_A=-\ln\hat y_A=-\ln(0.7594)=\mathbf{0.2753} $$

#### Secuencia B ($y=0$)


**n = 1:** $x_1=-1.0000,\ h_0=0.0000,\ s_0=0.0000$

$$ f_1=\sigma\big(0.7692\cdot(-1.0000)+(-0.1700)\cdot0.0000+0.6385\big)=\sigma(-0.1308)=\mathbf{0.4674} $$
$$ i_1=\sigma\big(-0.2122\cdot(-1.0000)+0.7113\cdot0.0000+1.1574\big)=\sigma(1.3696)=\mathbf{0.7973} $$
$$ \tilde s_1=\tanh\big(-1.1928\cdot(-1.0000)+1.1798\cdot0.0000+0.2243\big)=\tanh(1.4172)=\mathbf{0.8890} $$
$$ o_1=\sigma\big(0.2000\cdot(-1.0000)+(-0.2378)\cdot0.0000+1.1509\big)=\sigma(0.9509)=\mathbf{0.7213} $$
$$ s_1=f_1s_0+i_1\tilde s_1=0.4674\cdot0.0000+0.7973\cdot0.8890=\mathbf{0.7088} $$
$$ h_1=o_1\tanh(s_1)=0.7213\cdot\tanh(0.7088)=0.7213\cdot0.6099=\mathbf{0.4399} $$

**n = 2:** $x_2=0.5000,\ h_1=0.4399,\ s_1=0.7088$

$$ f_2=\sigma\big(0.7692\cdot0.5000+(-0.1700)\cdot0.4399+0.6385\big)=\sigma(0.9483)=\mathbf{0.7208} $$
$$ i_2=\sigma\big(-0.2122\cdot0.5000+0.7113\cdot0.4399+1.1574\big)=\sigma(1.3643)=\mathbf{0.7965} $$
$$ \tilde s_2=\tanh\big(-1.1928\cdot0.5000+1.1798\cdot0.4399+0.2243\big)=\tanh(0.1470)=\mathbf{0.1459} $$
$$ o_2=\sigma\big(0.2000\cdot0.5000+(-0.2378)\cdot0.4399+1.1509\big)=\sigma(1.1464)=\mathbf{0.7588} $$
$$ s_2=f_2s_1+i_2\tilde s_2=0.7208\cdot0.7088+0.7965\cdot0.1459=\mathbf{0.6271} $$
$$ h_2=o_2\tanh(s_2)=0.7588\cdot\tanh(0.6271)=0.7588\cdot0.5561=\mathbf{0.4220} $$
$$ z_B=v\,h_2+c=-1.7861\cdot0.4220+0.1558=\mathbf{-0.5979} $$
$$ \hat y_B=\sigma(-0.5979)=\mathbf{0.3548} $$
$$ L_B=-\ln(1-\hat y_B)=-\ln(0.6452)=\mathbf{0.4382} $$
$$ L^{(2)}=\tfrac12(L_A+L_B)=\tfrac12(0.2753+0.4382)=\mathbf{0.3567} $$
- A: $\hat y_A=0.7594$ $>0.5$ → correcta
- B: $\hat y_B=0.3548$ $<0.5$ → correcta
- Criterio: $L^{(2)}=0.3567$ $\ge 0.20$ → **NO** se cumple

### Paso 2 (k = 2). BPTT


#### Secuencia A

$$ \delta_z=\hat y-y=0.7594-1=\mathbf{-0.2406} $$
$$ \frac{\partial L}{\partial v}=\delta_z h_2=(-0.2406)\cdot(-0.5562)=\mathbf{0.1338},\qquad \frac{\partial L}{\partial c}=\delta_z=\mathbf{-0.2406} $$
$$ dh_2=\delta_z v=(-0.2406)\cdot(-1.7861)=\mathbf{0.4298} $$

**n = 2**

$$ do_2=dh_2\tanh(s_2)=0.4298\cdot(-0.7013)=\mathbf{-0.3014} $$
$$ ds_2=dh_2\,o_2\,(1-\tanh^2 s_2)+0=0.4298\cdot0.7931\cdot(1-0.4918)=\mathbf{0.1732} $$
$$ df_2=ds_2\,s_1=0.1732\cdot(-0.5387)=\mathbf{-0.0933} $$
$$ di_2=ds_2\,\tilde s_2=0.1732\cdot(-0.6822)=\mathbf{-0.1182} $$
$$ d\tilde s_2=ds_2\,i_2=0.1732\cdot0.6842=\mathbf{0.1185} $$
$$ \delta^f_2=df_2\,f_2(1-f_2)=(-0.0933)\cdot0.7483\cdot0.2517=\mathbf{-0.0176} $$
$$ \delta^i_2=di_2\,i_2(1-i_2)=(-0.1182)\cdot0.6842\cdot0.3158=\mathbf{-0.0255} $$
$$ \delta^s_2=d\tilde s_2\,(1-\tilde s_2^2)=0.1185\cdot0.5347=\mathbf{0.0634} $$
$$ \delta^o_2=do_2\,o_2(1-o_2)=(-0.3014)\cdot0.7931\cdot0.2069=\mathbf{-0.0495} $$
$$ dh_1=w^f\delta^f_2+w^i\delta^i_2+w^s\delta^s_2+w^o\delta^o_2 $$
$$ \quad=(-0.1700)\cdot(-0.0176)+0.7113\cdot(-0.0255)+1.1798\cdot0.0634+(-0.2378)\cdot(-0.0495)=\mathbf{0.0713} $$

**n = 1**

$$ do_1=dh_1\tanh(s_1)=0.0713\cdot(-0.4920)=\mathbf{-0.0351} $$
$$ ds_1=dh_1\,o_1\,(1-\tanh^2 s_1)+f_2\,ds_2=0.0713\cdot0.7943\cdot(1-0.2421)+0.7483\cdot0.1732=\mathbf{0.1726} $$
$$ df_1=ds_1\,s_0=0.1726\cdot0.0000=\mathbf{0.0000} $$
$$ di_1=ds_1\,\tilde s_1=0.1726\cdot(-0.7480)=\mathbf{-0.1291} $$
$$ d\tilde s_1=ds_1\,i_1=0.1726\cdot0.7202=\mathbf{0.1243} $$
$$ \delta^f_1=df_1\,f_1(1-f_1)=0.0000\cdot0.8034\cdot0.1966=\mathbf{0.0000} $$
$$ \delta^i_1=di_1\,i_1(1-i_1)=(-0.1291)\cdot0.7202\cdot0.2798=\mathbf{-0.0260} $$
$$ \delta^s_1=d\tilde s_1\,(1-\tilde s_1^2)=0.1243\cdot0.4404=\mathbf{0.0547} $$
$$ \delta^o_1=do_1\,o_1(1-o_1)=(-0.0351)\cdot0.7943\cdot0.2057=\mathbf{-0.0057} $$

**Gradientes de $L_A$** ($\delta^f_1=0$ porque $s_0=0$; los $w$ solo reciben $n=2$ porque $h_0=0$):

$$ \frac{\partial L}{\partial u^f}=0.0000\cdot1.0000+(-0.0176)\cdot0.5000=\mathbf{-0.0088} $$
$$ \frac{\partial L}{\partial w^f}=(-0.0176)\cdot(-0.3908)=\mathbf{0.0069},\qquad \frac{\partial L}{\partial b^f}=0.0000+(-0.0176)=\mathbf{-0.0176} $$
$$ \frac{\partial L}{\partial u^i}=(-0.0260)\cdot1.0000+(-0.0255)\cdot0.5000=\mathbf{-0.0388} $$
$$ \frac{\partial L}{\partial w^i}=(-0.0255)\cdot(-0.3908)=\mathbf{0.0100},\qquad \frac{\partial L}{\partial b^i}=(-0.0260)+(-0.0255)=\mathbf{-0.0515} $$
$$ \frac{\partial L}{\partial u^s}=0.0547\cdot1.0000+0.0634\cdot0.5000=\mathbf{0.0864} $$
$$ \frac{\partial L}{\partial w^s}=0.0634\cdot(-0.3908)=\mathbf{-0.0248},\qquad \frac{\partial L}{\partial b^s}=0.0547+0.0634=\mathbf{0.1181} $$
$$ \frac{\partial L}{\partial u^o}=(-0.0057)\cdot1.0000+(-0.0495)\cdot0.5000=\mathbf{-0.0305} $$
$$ \frac{\partial L}{\partial w^o}=(-0.0495)\cdot(-0.3908)=\mathbf{0.0193},\qquad \frac{\partial L}{\partial b^o}=(-0.0057)+(-0.0495)=\mathbf{-0.0552} $$

#### Secuencia B

$$ \delta_z=\hat y-y=0.3548-0=\mathbf{0.3548} $$
$$ \frac{\partial L}{\partial v}=\delta_z h_2=0.3548\cdot0.4220=\mathbf{0.1497},\qquad \frac{\partial L}{\partial c}=\delta_z=\mathbf{0.3548} $$
$$ dh_2=\delta_z v=0.3548\cdot(-1.7861)=\mathbf{-0.6338} $$

**n = 2**

$$ do_2=dh_2\tanh(s_2)=(-0.6338)\cdot0.5561=\mathbf{-0.3524} $$
$$ ds_2=dh_2\,o_2\,(1-\tanh^2 s_2)+0=(-0.6338)\cdot0.7588\cdot(1-0.3092)=\mathbf{-0.3322} $$
$$ df_2=ds_2\,s_1=(-0.3322)\cdot0.7088=\mathbf{-0.2355} $$
$$ di_2=ds_2\,\tilde s_2=(-0.3322)\cdot0.1459=\mathbf{-0.0485} $$
$$ d\tilde s_2=ds_2\,i_2=(-0.3322)\cdot0.7965=\mathbf{-0.2646} $$
$$ \delta^f_2=df_2\,f_2(1-f_2)=(-0.2355)\cdot0.7208\cdot0.2792=\mathbf{-0.0474} $$
$$ \delta^i_2=di_2\,i_2(1-i_2)=(-0.0485)\cdot0.7965\cdot0.2035=\mathbf{-0.0079} $$
$$ \delta^s_2=d\tilde s_2\,(1-\tilde s_2^2)=(-0.2646)\cdot0.9787=\mathbf{-0.2590} $$
$$ \delta^o_2=do_2\,o_2(1-o_2)=(-0.3524)\cdot0.7588\cdot0.2412=\mathbf{-0.0645} $$
$$ dh_1=w^f\delta^f_2+w^i\delta^i_2+w^s\delta^s_2+w^o\delta^o_2 $$
$$ \quad=(-0.1700)\cdot(-0.0474)+0.7113\cdot(-0.0079)+1.1798\cdot(-0.2590)+(-0.2378)\cdot(-0.0645)=\mathbf{-0.2877} $$

**n = 1**

$$ do_1=dh_1\tanh(s_1)=(-0.2877)\cdot0.6099=\mathbf{-0.1755} $$
$$ ds_1=dh_1\,o_1\,(1-\tanh^2 s_1)+f_2\,ds_2=(-0.2877)\cdot0.7213\cdot(1-0.3720)+0.7208\cdot(-0.3322)=\mathbf{-0.3698} $$
$$ df_1=ds_1\,s_0=(-0.3698)\cdot0.0000=\mathbf{-0.0000} $$
$$ di_1=ds_1\,\tilde s_1=(-0.3698)\cdot0.8890=\mathbf{-0.3287} $$
$$ d\tilde s_1=ds_1\,i_1=(-0.3698)\cdot0.7973=\mathbf{-0.2948} $$
$$ \delta^f_1=df_1\,f_1(1-f_1)=-0.0000\cdot0.4674\cdot0.5326=\mathbf{-0.0000} $$
$$ \delta^i_1=di_1\,i_1(1-i_1)=(-0.3287)\cdot0.7973\cdot0.2027=\mathbf{-0.0531} $$
$$ \delta^s_1=d\tilde s_1\,(1-\tilde s_1^2)=(-0.2948)\cdot0.2097=\mathbf{-0.0618} $$
$$ \delta^o_1=do_1\,o_1(1-o_1)=(-0.1755)\cdot0.7213\cdot0.2787=\mathbf{-0.0353} $$

**Gradientes de $L_B$** ($\delta^f_1=0$ porque $s_0=0$; los $w$ solo reciben $n=2$ porque $h_0=0$):

$$ \frac{\partial L}{\partial u^f}=-0.0000\cdot(-1.0000)+(-0.0474)\cdot0.5000=\mathbf{-0.0237} $$
$$ \frac{\partial L}{\partial w^f}=(-0.0474)\cdot0.4399=\mathbf{-0.0209},\qquad \frac{\partial L}{\partial b^f}=-0.0000+(-0.0474)=\mathbf{-0.0474} $$
$$ \frac{\partial L}{\partial u^i}=(-0.0531)\cdot(-1.0000)+(-0.0079)\cdot0.5000=\mathbf{0.0492} $$
$$ \frac{\partial L}{\partial w^i}=(-0.0079)\cdot0.4399=\mathbf{-0.0035},\qquad \frac{\partial L}{\partial b^i}=(-0.0531)+(-0.0079)=\mathbf{-0.0610} $$
$$ \frac{\partial L}{\partial u^s}=(-0.0618)\cdot(-1.0000)+(-0.2590)\cdot0.5000=\mathbf{-0.0677} $$
$$ \frac{\partial L}{\partial w^s}=(-0.2590)\cdot0.4399=\mathbf{-0.1139},\qquad \frac{\partial L}{\partial b^s}=(-0.0618)+(-0.2590)=\mathbf{-0.3208} $$
$$ \frac{\partial L}{\partial u^o}=(-0.0353)\cdot(-1.0000)+(-0.0645)\cdot0.5000=\mathbf{0.0030} $$
$$ \frac{\partial L}{\partial w^o}=(-0.0645)\cdot0.4399=\mathbf{-0.0284},\qquad \frac{\partial L}{\partial b^o}=(-0.0353)+(-0.0645)=\mathbf{-0.0998} $$

### Paso 3 (k = 2). Gradiente promedio y actualización $\theta^{(3)}=\theta^{(2)}-3.0\,\nabla L$

| Parámetro | $\partial L_A$ | $\partial L_B$ | $\nabla L=\tfrac12(A+B)$ | $\theta^{(2)}$ | $\theta^{(3)}$ |
|---|---|---|---|---|---|
| $u^{f}$ | -0.0088 | -0.0237 | -0.0162 | 0.7692 | 0.8180 |
| $w^{f}$ | 0.0069 | -0.0209 | -0.0070 | -0.1700 | -0.1491 |
| $b^{f}$ | -0.0176 | -0.0474 | -0.0325 | 0.6385 | 0.7359 |
| $u^{i}$ | -0.0388 | 0.0492 | 0.0052 | -0.2122 | -0.2278 |
| $w^{i}$ | 0.0100 | -0.0035 | 0.0033 | 0.7113 | 0.7015 |
| $b^{i}$ | -0.0515 | -0.0610 | -0.0563 | 1.1574 | 1.3262 |
| $u^{s}$ | 0.0864 | -0.0677 | 0.0094 | -1.1928 | -1.2210 |
| $w^{s}$ | -0.0248 | -0.1139 | -0.0693 | 1.1798 | 1.3879 |
| $b^{s}$ | 0.1181 | -0.3208 | -0.1013 | 0.2243 | 0.5283 |
| $u^{o}$ | -0.0305 | 0.0030 | -0.0137 | 0.2000 | 0.2412 |
| $w^{o}$ | 0.0193 | -0.0284 | -0.0045 | -0.2378 | -0.2242 |
| $b^{o}$ | -0.0552 | -0.0998 | -0.0775 | 1.1509 | 1.3834 |
| $v$ | 0.1338 | 0.1497 | 0.1418 | -1.7861 | -2.2114 |
| $c$ | -0.2406 | 0.3548 | 0.0571 | 0.1558 | -0.0155 |


## Iteración k = 3

### Parámetros $\theta^{(3)}$

| $u^{f}$ | $w^{f}$ | $b^{f}$ | $u^{i}$ | $w^{i}$ | $b^{i}$ | $u^{s}$ | $w^{s}$ | $b^{s}$ | $u^{o}$ | $w^{o}$ | $b^{o}$ | $v$ | $c$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.8180 | -0.1491 | 0.7359 | -0.2278 | 0.7015 | 1.3262 | -1.2210 | 1.3879 | 0.5283 | 0.2412 | -0.2242 | 1.3834 | -2.2114 | -0.0155 |

### Paso 1 (k = 3). Pasada hacia adelante


#### Secuencia A ($y=1$)


**n = 1:** $x_1=1.0000,\ h_0=0.0000,\ s_0=0.0000$

$$ f_1=\sigma\big(0.8180\cdot1.0000+(-0.1491)\cdot0.0000+0.7359\big)=\sigma(1.5539)=\mathbf{0.8255} $$
$$ i_1=\sigma\big(-0.2278\cdot1.0000+0.7015\cdot0.0000+1.3262\big)=\sigma(1.0984)=\mathbf{0.7500} $$
$$ \tilde s_1=\tanh\big(-1.2210\cdot1.0000+1.3879\cdot0.0000+0.5283\big)=\tanh(-0.6926)=\mathbf{-0.5997} $$
$$ o_1=\sigma\big(0.2412\cdot1.0000+(-0.2242)\cdot0.0000+1.3834\big)=\sigma(1.6246)=\mathbf{0.8354} $$
$$ s_1=f_1s_0+i_1\tilde s_1=0.8255\cdot0.0000+0.7500\cdot(-0.5997)=\mathbf{-0.4497} $$
$$ h_1=o_1\tanh(s_1)=0.8354\cdot\tanh(-0.4497)=0.8354\cdot(-0.4217)=\mathbf{-0.3523} $$

**n = 2:** $x_2=0.5000,\ h_1=-0.3523,\ s_1=-0.4497$

$$ f_2=\sigma\big(0.8180\cdot0.5000+(-0.1491)\cdot(-0.3523)+0.7359\big)=\sigma(1.1974)=\mathbf{0.7681} $$
$$ i_2=\sigma\big(-0.2278\cdot0.5000+0.7015\cdot(-0.3523)+1.3262\big)=\sigma(0.9652)=\mathbf{0.7242} $$
$$ \tilde s_2=\tanh\big(-1.2210\cdot0.5000+1.3879\cdot(-0.3523)+0.5283\big)=\tanh(-0.5711)=\mathbf{-0.5161} $$
$$ o_2=\sigma\big(0.2412\cdot0.5000+(-0.2242)\cdot(-0.3523)+1.3834\big)=\sigma(1.5830)=\mathbf{0.8296} $$
$$ s_2=f_2s_1+i_2\tilde s_2=0.7681\cdot(-0.4497)+0.7242\cdot(-0.5161)=\mathbf{-0.7192} $$
$$ h_2=o_2\tanh(s_2)=0.8296\cdot\tanh(-0.7192)=0.8296\cdot(-0.6164)=\mathbf{-0.5114} $$
$$ z_A=v\,h_2+c=-2.2114\cdot(-0.5114)+-0.0155=\mathbf{1.1154} $$
$$ \hat y_A=\sigma(1.1154)=\mathbf{0.7531} $$
$$ L_A=-\ln\hat y_A=-\ln(0.7531)=\mathbf{0.2835} $$

#### Secuencia B ($y=0$)


**n = 1:** $x_1=-1.0000,\ h_0=0.0000,\ s_0=0.0000$

$$ f_1=\sigma\big(0.8180\cdot(-1.0000)+(-0.1491)\cdot0.0000+0.7359\big)=\sigma(-0.0820)=\mathbf{0.4795} $$
$$ i_1=\sigma\big(-0.2278\cdot(-1.0000)+0.7015\cdot0.0000+1.3262\big)=\sigma(1.5540)=\mathbf{0.8255} $$
$$ \tilde s_1=\tanh\big(-1.2210\cdot(-1.0000)+1.3879\cdot0.0000+0.5283\big)=\tanh(1.7493)=\mathbf{0.9413} $$
$$ o_1=\sigma\big(0.2412\cdot(-1.0000)+(-0.2242)\cdot0.0000+1.3834\big)=\sigma(1.1422)=\mathbf{0.7581} $$
$$ s_1=f_1s_0+i_1\tilde s_1=0.4795\cdot0.0000+0.8255\cdot0.9413=\mathbf{0.7770} $$
$$ h_1=o_1\tanh(s_1)=0.7581\cdot\tanh(0.7770)=0.7581\cdot0.6510=\mathbf{0.4935} $$

**n = 2:** $x_2=0.5000,\ h_1=0.4935,\ s_1=0.7770$

$$ f_2=\sigma\big(0.8180\cdot0.5000+(-0.1491)\cdot0.4935+0.7359\big)=\sigma(1.0713)=\mathbf{0.7448} $$
$$ i_2=\sigma\big(-0.2278\cdot0.5000+0.7015\cdot0.4935+1.3262\big)=\sigma(1.5585)=\mathbf{0.8261} $$
$$ \tilde s_2=\tanh\big(-1.2210\cdot0.5000+1.3879\cdot0.4935+0.5283\big)=\tanh(0.6028)=\mathbf{0.5390} $$
$$ o_2=\sigma\big(0.2412\cdot0.5000+(-0.2242)\cdot0.4935+1.3834\big)=\sigma(1.3933)=\mathbf{0.8011} $$
$$ s_2=f_2s_1+i_2\tilde s_2=0.7448\cdot0.7770+0.8261\cdot0.5390=\mathbf{1.0241} $$
$$ h_2=o_2\tanh(s_2)=0.8011\cdot\tanh(1.0241)=0.8011\cdot0.7715=\mathbf{0.6181} $$
$$ z_B=v\,h_2+c=-2.2114\cdot0.6181+-0.0155=\mathbf{-1.3824} $$
$$ \hat y_B=\sigma(-1.3824)=\mathbf{0.2006} $$
$$ L_B=-\ln(1-\hat y_B)=-\ln(0.7994)=\mathbf{0.2239} $$
$$ L^{(3)}=\tfrac12(L_A+L_B)=\tfrac12(0.2835+0.2239)=\mathbf{0.2537} $$
- A: $\hat y_A=0.7531$ $>0.5$ → correcta
- B: $\hat y_B=0.2006$ $<0.5$ → correcta
- Criterio: $L^{(3)}=0.2537$ $\ge 0.20$ → **NO** se cumple

### Paso 2 (k = 3). BPTT


#### Secuencia A

$$ \delta_z=\hat y-y=0.7531-1=\mathbf{-0.2469} $$
$$ \frac{\partial L}{\partial v}=\delta_z h_2=(-0.2469)\cdot(-0.5114)=\mathbf{0.1262},\qquad \frac{\partial L}{\partial c}=\delta_z=\mathbf{-0.2469} $$
$$ dh_2=\delta_z v=(-0.2469)\cdot(-2.2114)=\mathbf{0.5459} $$

**n = 2**

$$ do_2=dh_2\tanh(s_2)=0.5459\cdot(-0.6164)=\mathbf{-0.3365} $$
$$ ds_2=dh_2\,o_2\,(1-\tanh^2 s_2)+0=0.5459\cdot0.8296\cdot(1-0.3800)=\mathbf{0.2808} $$
$$ df_2=ds_2\,s_1=0.2808\cdot(-0.4497)=\mathbf{-0.1263} $$
$$ di_2=ds_2\,\tilde s_2=0.2808\cdot(-0.5161)=\mathbf{-0.1449} $$
$$ d\tilde s_2=ds_2\,i_2=0.2808\cdot0.7242=\mathbf{0.2034} $$
$$ \delta^f_2=df_2\,f_2(1-f_2)=(-0.1263)\cdot0.7681\cdot0.2319=\mathbf{-0.0225} $$
$$ \delta^i_2=di_2\,i_2(1-i_2)=(-0.1449)\cdot0.7242\cdot0.2758=\mathbf{-0.0290} $$
$$ \delta^s_2=d\tilde s_2\,(1-\tilde s_2^2)=0.2034\cdot0.7336=\mathbf{0.1492} $$
$$ \delta^o_2=do_2\,o_2(1-o_2)=(-0.3365)\cdot0.8296\cdot0.1704=\mathbf{-0.0476} $$
$$ dh_1=w^f\delta^f_2+w^i\delta^i_2+w^s\delta^s_2+w^o\delta^o_2 $$
$$ \quad=(-0.1491)\cdot(-0.0225)+0.7015\cdot(-0.0290)+1.3879\cdot0.1492+(-0.2242)\cdot(-0.0476)=\mathbf{0.2008} $$

**n = 1**

$$ do_1=dh_1\tanh(s_1)=0.2008\cdot(-0.4217)=\mathbf{-0.0847} $$
$$ ds_1=dh_1\,o_1\,(1-\tanh^2 s_1)+f_2\,ds_2=0.2008\cdot0.8354\cdot(1-0.1778)+0.7681\cdot0.2808=\mathbf{0.3536} $$
$$ df_1=ds_1\,s_0=0.3536\cdot0.0000=\mathbf{0.0000} $$
$$ di_1=ds_1\,\tilde s_1=0.3536\cdot(-0.5997)=\mathbf{-0.2120} $$
$$ d\tilde s_1=ds_1\,i_1=0.3536\cdot0.7500=\mathbf{0.2652} $$
$$ \delta^f_1=df_1\,f_1(1-f_1)=0.0000\cdot0.8255\cdot0.1745=\mathbf{0.0000} $$
$$ \delta^i_1=di_1\,i_1(1-i_1)=(-0.2120)\cdot0.7500\cdot0.2500=\mathbf{-0.0398} $$
$$ \delta^s_1=d\tilde s_1\,(1-\tilde s_1^2)=0.2652\cdot0.6404=\mathbf{0.1698} $$
$$ \delta^o_1=do_1\,o_1(1-o_1)=(-0.0847)\cdot0.8354\cdot0.1646=\mathbf{-0.0116} $$

**Gradientes de $L_A$** ($\delta^f_1=0$ porque $s_0=0$; los $w$ solo reciben $n=2$ porque $h_0=0$):

$$ \frac{\partial L}{\partial u^f}=0.0000\cdot1.0000+(-0.0225)\cdot0.5000=\mathbf{-0.0112} $$
$$ \frac{\partial L}{\partial w^f}=(-0.0225)\cdot(-0.3523)=\mathbf{0.0079},\qquad \frac{\partial L}{\partial b^f}=0.0000+(-0.0225)=\mathbf{-0.0225} $$
$$ \frac{\partial L}{\partial u^i}=(-0.0398)\cdot1.0000+(-0.0290)\cdot0.5000=\mathbf{-0.0542} $$
$$ \frac{\partial L}{\partial w^i}=(-0.0290)\cdot(-0.3523)=\mathbf{0.0102},\qquad \frac{\partial L}{\partial b^i}=(-0.0398)+(-0.0290)=\mathbf{-0.0687} $$
$$ \frac{\partial L}{\partial u^s}=0.1698\cdot1.0000+0.1492\cdot0.5000=\mathbf{0.2444} $$
$$ \frac{\partial L}{\partial w^s}=0.1492\cdot(-0.3523)=\mathbf{-0.0526},\qquad \frac{\partial L}{\partial b^s}=0.1698+0.1492=\mathbf{0.3190} $$
$$ \frac{\partial L}{\partial u^o}=(-0.0116)\cdot1.0000+(-0.0476)\cdot0.5000=\mathbf{-0.0354} $$
$$ \frac{\partial L}{\partial w^o}=(-0.0476)\cdot(-0.3523)=\mathbf{0.0168},\qquad \frac{\partial L}{\partial b^o}=(-0.0116)+(-0.0476)=\mathbf{-0.0592} $$

#### Secuencia B

$$ \delta_z=\hat y-y=0.2006-0=\mathbf{0.2006} $$
$$ \frac{\partial L}{\partial v}=\delta_z h_2=0.2006\cdot0.6181=\mathbf{0.1240},\qquad \frac{\partial L}{\partial c}=\delta_z=\mathbf{0.2006} $$
$$ dh_2=\delta_z v=0.2006\cdot(-2.2114)=\mathbf{-0.4437} $$

**n = 2**

$$ do_2=dh_2\tanh(s_2)=(-0.4437)\cdot0.7715=\mathbf{-0.3423} $$
$$ ds_2=dh_2\,o_2\,(1-\tanh^2 s_2)+0=(-0.4437)\cdot0.8011\cdot(1-0.5953)=\mathbf{-0.1439} $$
$$ df_2=ds_2\,s_1=(-0.1439)\cdot0.7770=\mathbf{-0.1118} $$
$$ di_2=ds_2\,\tilde s_2=(-0.1439)\cdot0.5390=\mathbf{-0.0775} $$
$$ d\tilde s_2=ds_2\,i_2=(-0.1439)\cdot0.8261=\mathbf{-0.1188} $$
$$ \delta^f_2=df_2\,f_2(1-f_2)=(-0.1118)\cdot0.7448\cdot0.2552=\mathbf{-0.0212} $$
$$ \delta^i_2=di_2\,i_2(1-i_2)=(-0.0775)\cdot0.8261\cdot0.1739=\mathbf{-0.0111} $$
$$ \delta^s_2=d\tilde s_2\,(1-\tilde s_2^2)=(-0.1188)\cdot0.7094=\mathbf{-0.0843} $$
$$ \delta^o_2=do_2\,o_2(1-o_2)=(-0.3423)\cdot0.8011\cdot0.1989=\mathbf{-0.0545} $$
$$ dh_1=w^f\delta^f_2+w^i\delta^i_2+w^s\delta^s_2+w^o\delta^o_2 $$
$$ \quad=(-0.1491)\cdot(-0.0212)+0.7015\cdot(-0.0111)+1.3879\cdot(-0.0843)+(-0.2242)\cdot(-0.0545)=\mathbf{-0.1094} $$

**n = 1**

$$ do_1=dh_1\tanh(s_1)=(-0.1094)\cdot0.6510=\mathbf{-0.0712} $$
$$ ds_1=dh_1\,o_1\,(1-\tanh^2 s_1)+f_2\,ds_2=(-0.1094)\cdot0.7581\cdot(1-0.4238)+0.7448\cdot(-0.1439)=\mathbf{-0.1550} $$
$$ df_1=ds_1\,s_0=(-0.1550)\cdot0.0000=\mathbf{-0.0000} $$
$$ di_1=ds_1\,\tilde s_1=(-0.1550)\cdot0.9413=\mathbf{-0.1459} $$
$$ d\tilde s_1=ds_1\,i_1=(-0.1550)\cdot0.8255=\mathbf{-0.1279} $$
$$ \delta^f_1=df_1\,f_1(1-f_1)=-0.0000\cdot0.4795\cdot0.5205=\mathbf{-0.0000} $$
$$ \delta^i_1=di_1\,i_1(1-i_1)=(-0.1459)\cdot0.8255\cdot0.1745=\mathbf{-0.0210} $$
$$ \delta^s_1=d\tilde s_1\,(1-\tilde s_1^2)=(-0.1279)\cdot0.1140=\mathbf{-0.0146} $$
$$ \delta^o_1=do_1\,o_1(1-o_1)=(-0.0712)\cdot0.7581\cdot0.2419=\mathbf{-0.0131} $$

**Gradientes de $L_B$** ($\delta^f_1=0$ porque $s_0=0$; los $w$ solo reciben $n=2$ porque $h_0=0$):

$$ \frac{\partial L}{\partial u^f}=-0.0000\cdot(-1.0000)+(-0.0212)\cdot0.5000=\mathbf{-0.0106} $$
$$ \frac{\partial L}{\partial w^f}=(-0.0212)\cdot0.4935=\mathbf{-0.0105},\qquad \frac{\partial L}{\partial b^f}=-0.0000+(-0.0212)=\mathbf{-0.0212} $$
$$ \frac{\partial L}{\partial u^i}=(-0.0210)\cdot(-1.0000)+(-0.0111)\cdot0.5000=\mathbf{0.0154} $$
$$ \frac{\partial L}{\partial w^i}=(-0.0111)\cdot0.4935=\mathbf{-0.0055},\qquad \frac{\partial L}{\partial b^i}=(-0.0210)+(-0.0111)=\mathbf{-0.0321} $$
$$ \frac{\partial L}{\partial u^s}=(-0.0146)\cdot(-1.0000)+(-0.0843)\cdot0.5000=\mathbf{-0.0276} $$
$$ \frac{\partial L}{\partial w^s}=(-0.0843)\cdot0.4935=\mathbf{-0.0416},\qquad \frac{\partial L}{\partial b^s}=(-0.0146)+(-0.0843)=\mathbf{-0.0989} $$
$$ \frac{\partial L}{\partial u^o}=(-0.0131)\cdot(-1.0000)+(-0.0545)\cdot0.5000=\mathbf{-0.0142} $$
$$ \frac{\partial L}{\partial w^o}=(-0.0545)\cdot0.4935=\mathbf{-0.0269},\qquad \frac{\partial L}{\partial b^o}=(-0.0131)+(-0.0545)=\mathbf{-0.0676} $$

### Paso 3 (k = 3). Gradiente promedio y actualización $\theta^{(4)}=\theta^{(3)}-3.0\,\nabla L$

| Parámetro | $\partial L_A$ | $\partial L_B$ | $\nabla L=\tfrac12(A+B)$ | $\theta^{(3)}$ | $\theta^{(4)}$ |
|---|---|---|---|---|---|
| $u^{f}$ | -0.0112 | -0.0106 | -0.0109 | 0.8180 | 0.8508 |
| $w^{f}$ | 0.0079 | -0.0105 | -0.0013 | -0.1491 | -0.1452 |
| $b^{f}$ | -0.0225 | -0.0212 | -0.0219 | 0.7359 | 0.8015 |
| $u^{i}$ | -0.0542 | 0.0154 | -0.0194 | -0.2278 | -0.1696 |
| $w^{i}$ | 0.0102 | -0.0055 | 0.0024 | 0.7015 | 0.6945 |
| $b^{i}$ | -0.0687 | -0.0321 | -0.0504 | 1.3262 | 1.4775 |
| $u^{s}$ | 0.2444 | -0.0276 | 0.1084 | -1.2210 | -1.5462 |
| $w^{s}$ | -0.0526 | -0.0416 | -0.0471 | 1.3879 | 1.5291 |
| $b^{s}$ | 0.3190 | -0.0989 | 0.1101 | 0.5283 | 0.1982 |
| $u^{o}$ | -0.0354 | -0.0142 | -0.0248 | 0.2412 | 0.3156 |
| $w^{o}$ | 0.0168 | -0.0269 | -0.0051 | -0.2242 | -0.2090 |
| $b^{o}$ | -0.0592 | -0.0676 | -0.0634 | 1.3834 | 1.5736 |
| $v$ | 0.1262 | 0.1240 | 0.1251 | -2.2114 | -2.5868 |
| $c$ | -0.2469 | 0.2006 | -0.0231 | -0.0155 | 0.0539 |


## Iteración k = 4

### Parámetros $\theta^{(4)}$

| $u^{f}$ | $w^{f}$ | $b^{f}$ | $u^{i}$ | $w^{i}$ | $b^{i}$ | $u^{s}$ | $w^{s}$ | $b^{s}$ | $u^{o}$ | $w^{o}$ | $b^{o}$ | $v$ | $c$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.8508 | -0.1452 | 0.8015 | -0.1696 | 0.6945 | 1.4775 | -1.5462 | 1.5291 | 0.1982 | 0.3156 | -0.2090 | 1.5736 | -2.5868 | 0.0539 |

### Paso 1 (k = 4). Pasada hacia adelante


#### Secuencia A ($y=1$)


**n = 1:** $x_1=1.0000,\ h_0=0.0000,\ s_0=0.0000$

$$ f_1=\sigma\big(0.8508\cdot1.0000+(-0.1452)\cdot0.0000+0.8015\big)=\sigma(1.6523)=\mathbf{0.8392} $$
$$ i_1=\sigma\big(-0.1696\cdot1.0000+0.6945\cdot0.0000+1.4775\big)=\sigma(1.3079)=\mathbf{0.7872} $$
$$ \tilde s_1=\tanh\big(-1.5462\cdot1.0000+1.5291\cdot0.0000+0.1982\big)=\tanh(-1.3481)=\mathbf{-0.8736} $$
$$ o_1=\sigma\big(0.3156\cdot1.0000+(-0.2090)\cdot0.0000+1.5736\big)=\sigma(1.8892)=\mathbf{0.8687} $$
$$ s_1=f_1s_0+i_1\tilde s_1=0.8392\cdot0.0000+0.7872\cdot(-0.8736)=\mathbf{-0.6877} $$
$$ h_1=o_1\tanh(s_1)=0.8687\cdot\tanh(-0.6877)=0.8687\cdot(-0.5965)=\mathbf{-0.5181} $$

**n = 2:** $x_2=0.5000,\ h_1=-0.5181,\ s_1=-0.6877$

$$ f_2=\sigma\big(0.8508\cdot0.5000+(-0.1452)\cdot(-0.5181)+0.8015\big)=\sigma(1.3022)=\mathbf{0.7862} $$
$$ i_2=\sigma\big(-0.1696\cdot0.5000+0.6945\cdot(-0.5181)+1.4775\big)=\sigma(1.0329)=\mathbf{0.7375} $$
$$ \tilde s_2=\tanh\big(-1.5462\cdot0.5000+1.5291\cdot(-0.5181)+0.1982\big)=\tanh(-1.3673)=\mathbf{-0.8781} $$
$$ o_2=\sigma\big(0.3156\cdot0.5000+(-0.2090)\cdot(-0.5181)+1.5736\big)=\sigma(1.8397)=\mathbf{0.8629} $$
$$ s_2=f_2s_1+i_2\tilde s_2=0.7862\cdot(-0.6877)+0.7375\cdot(-0.8781)=\mathbf{-1.1882} $$
$$ h_2=o_2\tanh(s_2)=0.8629\cdot\tanh(-1.1882)=0.8629\cdot(-0.8300)=\mathbf{-0.7162} $$
$$ z_A=v\,h_2+c=-2.5868\cdot(-0.7162)+0.0539=\mathbf{1.9066} $$
$$ \hat y_A=\sigma(1.9066)=\mathbf{0.8706} $$
$$ L_A=-\ln\hat y_A=-\ln(0.8706)=\mathbf{0.1385} $$

#### Secuencia B ($y=0$)


**n = 1:** $x_1=-1.0000,\ h_0=0.0000,\ s_0=0.0000$

$$ f_1=\sigma\big(0.8508\cdot(-1.0000)+(-0.1452)\cdot0.0000+0.8015\big)=\sigma(-0.0492)=\mathbf{0.4877} $$
$$ i_1=\sigma\big(-0.1696\cdot(-1.0000)+0.6945\cdot0.0000+1.4775\big)=\sigma(1.6471)=\mathbf{0.8385} $$
$$ \tilde s_1=\tanh\big(-1.5462\cdot(-1.0000)+1.5291\cdot0.0000+0.1982\big)=\tanh(1.7444)=\mathbf{0.9407} $$
$$ o_1=\sigma\big(0.3156\cdot(-1.0000)+(-0.2090)\cdot0.0000+1.5736\big)=\sigma(1.2580)=\mathbf{0.7787} $$
$$ s_1=f_1s_0+i_1\tilde s_1=0.4877\cdot0.0000+0.8385\cdot0.9407=\mathbf{0.7888} $$
$$ h_1=o_1\tanh(s_1)=0.7787\cdot\tanh(0.7888)=0.7787\cdot0.6577=\mathbf{0.5122} $$

**n = 2:** $x_2=0.5000,\ h_1=0.5122,\ s_1=0.7888$

$$ f_2=\sigma\big(0.8508\cdot0.5000+(-0.1452)\cdot0.5122+0.8015\big)=\sigma(1.1525)=\mathbf{0.7600} $$
$$ i_2=\sigma\big(-0.1696\cdot0.5000+0.6945\cdot0.5122+1.4775\big)=\sigma(1.7484)=\mathbf{0.8518} $$
$$ \tilde s_2=\tanh\big(-1.5462\cdot0.5000+1.5291\cdot0.5122+0.1982\big)=\tanh(0.2082)=\mathbf{0.2052} $$
$$ o_2=\sigma\big(0.3156\cdot0.5000+(-0.2090)\cdot0.5122+1.5736\big)=\sigma(1.6244)=\mathbf{0.8354} $$
$$ s_2=f_2s_1+i_2\tilde s_2=0.7600\cdot0.7888+0.8518\cdot0.2052=\mathbf{0.7743} $$
$$ h_2=o_2\tanh(s_2)=0.8354\cdot\tanh(0.7743)=0.8354\cdot0.6494=\mathbf{0.5425} $$
$$ z_B=v\,h_2+c=-2.5868\cdot0.5425+0.0539=\mathbf{-1.3496} $$
$$ \hat y_B=\sigma(-1.3496)=\mathbf{0.2059} $$
$$ L_B=-\ln(1-\hat y_B)=-\ln(0.7941)=\mathbf{0.2306} $$
$$ L^{(4)}=\tfrac12(L_A+L_B)=\tfrac12(0.1385+0.2306)=\mathbf{0.1846} $$
- A: $\hat y_A=0.8706$ $>0.5$ → correcta
- B: $\hat y_B=0.2059$ $<0.5$ → correcta
- Criterio: $L^{(4)}=0.1846$ $<0.20$ → **SÍ** se cumple


## Tablas de entrega

### Tabla 1. Pasada hacia adelante

| k | Seq | n | $x_n$ | $f_n$ | $i_n$ | $\tilde s_n$ | $o_n$ | $s_n$ | $h_n$ |
|---|---|---|---|---|---|---|---|---|---|
| 0 | A | 1 | 1.0000 | 0.7685 | 0.6682 | -0.1974 | 0.7109 | -0.1319 | -0.0932 |
| 0 | A | 2 | 0.5000 | 0.7045 | 0.6758 | -0.0339 | 0.7064 | -0.1158 | -0.0814 |
| 0 | B | 1 | -1.0000 | 0.4502 | 0.7503 | 0.6640 | 0.6682 | 0.4982 | 0.3078 |
| 0 | B | 2 | 0.5000 | 0.6875 | 0.7341 | 0.3159 | 0.6808 | 0.5744 | 0.3531 |
| 1 | A | 1 | 1.0000 | 0.7834 | 0.6848 | -0.4665 | 0.7466 | -0.3195 | -0.2307 |
| 1 | A | 2 | 0.5000 | 0.7240 | 0.6737 | -0.2983 | 0.7455 | -0.4322 | -0.3035 |
| 1 | B | 1 | -1.0000 | 0.4572 | 0.7731 | 0.8397 | 0.6916 | 0.6491 | 0.3950 |
| 1 | B | 2 | 0.5000 | 0.7002 | 0.7628 | 0.3145 | 0.7122 | 0.6944 | 0.4279 |
| 2 | A | 1 | 1.0000 | 0.8034 | 0.7202 | -0.7480 | 0.7943 | -0.5387 | -0.3908 |
| 2 | A | 2 | 0.5000 | 0.7483 | 0.6842 | -0.6822 | 0.7931 | -0.8699 | -0.5562 |
| 2 | B | 1 | -1.0000 | 0.4674 | 0.7973 | 0.8890 | 0.7213 | 0.7088 | 0.4399 |
| 2 | B | 2 | 0.5000 | 0.7208 | 0.7965 | 0.1459 | 0.7588 | 0.6271 | 0.4220 |
| 3 | A | 1 | 1.0000 | 0.8255 | 0.7500 | -0.5997 | 0.8354 | -0.4497 | -0.3523 |
| 3 | A | 2 | 0.5000 | 0.7681 | 0.7242 | -0.5161 | 0.8296 | -0.7192 | -0.5114 |
| 3 | B | 1 | -1.0000 | 0.4795 | 0.8255 | 0.9413 | 0.7581 | 0.7770 | 0.4935 |
| 3 | B | 2 | 0.5000 | 0.7448 | 0.8261 | 0.5390 | 0.8011 | 1.0241 | 0.6181 |
| 4 | A | 1 | 1.0000 | 0.8392 | 0.7872 | -0.8736 | 0.8687 | -0.6877 | -0.5181 |
| 4 | A | 2 | 0.5000 | 0.7862 | 0.7375 | -0.8781 | 0.8629 | -1.1882 | -0.7162 |
| 4 | B | 1 | -1.0000 | 0.4877 | 0.8385 | 0.9407 | 0.7787 | 0.7888 | 0.5122 |
| 4 | B | 2 | 0.5000 | 0.7600 | 0.8518 | 0.2052 | 0.8354 | 0.7743 | 0.5425 |

### Tabla 2. Pérdida y clasificación

| k | $z_A$ | $z_B$ | $\hat y_A$ | $\hat y_B$ | $L_A$ | $L_B$ | $L^{(k)}$ | ¿A correcta? | ¿B correcta? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.8814 | 0.4469 | 0.7071 | 0.6099 | 0.3466 | 0.9414 | 0.6440 | sí | no |
| 1 | 0.7369 | -0.2570 | 0.6763 | 0.4361 | 0.3911 | 0.5729 | 0.4820 | sí | sí |
| 2 | 1.1493 | -0.5979 | 0.7594 | 0.3548 | 0.2753 | 0.4382 | 0.3567 | sí | sí |
| 3 | 1.1154 | -1.3824 | 0.7531 | 0.2006 | 0.2835 | 0.2239 | 0.2537 | sí | sí |
| 4 | 1.9066 | -1.3496 | 0.8706 | 0.2059 | 0.1385 | 0.2306 | 0.1846 | sí | sí |

### Tabla 3. Trayectoria de los 14 pesos

| Parámetro | k=0 | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| $u^{f}$ | 0.7000 | 0.7286 | 0.7692 | 0.8180 | 0.8508 |
| $w^{f}$ | -0.2000 | -0.1858 | -0.1700 | -0.1491 | -0.1452 |
| $b^{f}$ | 0.5000 | 0.5571 | 0.6385 | 0.7359 | 0.8015 |
| $u^{i}$ | -0.2000 | -0.2249 | -0.2122 | -0.2278 | -0.1696 |
| $w^{i}$ | 0.7000 | 0.7084 | 0.7113 | 0.7015 | 0.6945 |
| $b^{i}$ | 0.9000 | 1.0009 | 1.1574 | 1.3262 | 1.4775 |
| $u^{s}$ | -0.5000 | -0.8628 | -1.1928 | -1.2210 | -1.5462 |
| $w^{s}$ | 0.9000 | 1.0119 | 1.1798 | 1.3879 | 1.5291 |
| $b^{s}$ | 0.3000 | 0.3572 | 0.2243 | 0.5283 | 0.1982 |
| $u^{o}$ | 0.1000 | 0.1364 | 0.2000 | 0.2412 | 0.3156 |
| $w^{o}$ | -0.3000 | -0.2692 | -0.2378 | -0.2242 | -0.2090 |
| $b^{o}$ | 0.8000 | 0.9442 | 1.1509 | 1.3834 | 1.5736 |
| $v$ | -1.0000 | -1.3588 | -1.7861 | -2.2114 | -2.5868 |
| $c$ | 0.8000 | 0.3245 | 0.1558 | -0.0155 | 0.0539 |

## Convergencia (tareas 4 y 5)

- $k=3$: $L^{(3)}=0.2537\ge 0.20$ → **no** se cumple (aunque A y B ya están bien clasificadas).
- $k=4$: $L^{(4)}=0.1846<0.20$, $\hat y_A=0.8706>0.5$ y $\hat y_B=0.2059<0.5$ → **sí** se cumple. Convergencia en $k=4$.
- Con $\theta^{(0)}$ queda mal clasificada la secuencia B ($\hat y_B=0.6099\ge 0.5$).

## Tarea 6. Interpretación

1. **Evolución de $L$.** $L^{(k)}=0.6440,\ 0.4820,\ 0.3567,\ 0.2537,\ 0.1846$: baja en cada iteración, es monótona decreciente.
2. **¿Es monótona la trayectoria de cada peso?** No todos. Son monótonos $u^f, w^f, b^f, b^i, u^s, w^s, u^o, w^o, b^o$ y $v$. No lo son $u^i, w^i, b^s$ y $c$ (por ejemplo, $c$: 0.8000, 0.3245, 0.1558, −0.0155, 0.0539). Que la pérdida baje no obliga a que cada peso se mueva siempre en la misma dirección: el gradiente de un peso cambia de signo cuando cambian los demás.
3. **Signo de $h_2$ y papel de $v$.** En A, $h_2$ es negativo en todas las iteraciones (−0.0814 en $k=0$, −0.7162 en $k=4$); en B es positivo (0.3531 en $k=0$, 0.5425 en $k=4$). Como $v$ es negativo y crece en magnitud ($-1.0\to-2.5868$), $z=v h_2+c$ queda positivo para A ($z_A=1.9066$ en $k=4$) y negativo para B ($z_B=-1.3496$). Así $v$ convierte el signo de $h_2$ en el signo del logit y separa las clases; $c$ solo desplaza.
4. **Por qué importa que $s_1$ llegue a $n=2$, y el papel de $f_2$.** Las dos reseñas terminan en la misma palabra ($x_2=0.5$), así que en $n=2$ lo único que las distingue es lo que trae la celda desde $n=1$. Esa memoria entra por $s_2=f_2 s_1+i_2\tilde s_2$, y $f_2$ decide cuánto de $s_1$ se conserva. En $k=4$: $f_2=0.7862$ (A) y $0.7600$ (B); $s_1=-0.6877$ (A) y $0.7888$ (B); entonces $f_2 s_1=-0.5406$ (A) y $+0.5995$ (B). Ese término lleva el signo de la primera palabra (great/awful) hasta la salida. Una RNN simple tendría que pasar esa información solo por $h_1$, a través de $W$ y una tanh; la LSTM la conserva casi intacta gracias a una compuerta de olvido cercana a 1.
