# Tarea 3 — Proyecto Integrador (sección 4.8.1–4.8.17): solución de referencia verificada

Qué es esto: los números correctos para que tú hagas el ejercicio a mano y compruebes cada paso. Fueron calculados con Python (el enunciado prohíbe Python en TU entrega a mano; aquí solo sirve de llave de verificación). Redondeo: 4 decimales al mostrar; si calculas a mano redondeando en cada paso, difieres hasta ±0.002 (el enunciado lo acepta).

**Verificaciones hechas (observado):** (a) los 14 gradientes analíticos del Ejercicio 1 coinciden con diferencias finitas, error máximo 1.1e-10; (b) el criterio de convergencia del enunciado se cumple exactamente como lo afirma (no en k=3, sí en k=4; K*=6 en el Ejercicio 2).

## Ejercicio 1 — LSTM escalar, K* = 4 actualizaciones

### Tabla 1. Pasada hacia adelante (k = 0 … 4)

**k = 0**

| Seq | n | x_n | f_n | i_n | s~_n | o_n | s_n | h_n |
|---|---|---|---|---|---|---|---|---|
| A | 1 | 1.0 | 0.7685 | 0.6682 | -0.1974 | 0.7109 | -0.1319 | -0.0932 |
| A | 2 | 0.5 | 0.7045 | 0.6758 | -0.0339 | 0.7064 | -0.1158 | -0.0814 |
| B | 1 | -1.0 | 0.4502 | 0.7503 | 0.6640 | 0.6682 | 0.4982 | 0.3078 |
| B | 2 | 0.5 | 0.6875 | 0.7341 | 0.3159 | 0.6808 | 0.5744 | 0.3531 |

**k = 1**

| Seq | n | x_n | f_n | i_n | s~_n | o_n | s_n | h_n |
|---|---|---|---|---|---|---|---|---|
| A | 1 | 1.0 | 0.7834 | 0.6848 | -0.4665 | 0.7466 | -0.3195 | -0.2307 |
| A | 2 | 0.5 | 0.7240 | 0.6737 | -0.2983 | 0.7455 | -0.4322 | -0.3035 |
| B | 1 | -1.0 | 0.4572 | 0.7731 | 0.8397 | 0.6916 | 0.6491 | 0.3950 |
| B | 2 | 0.5 | 0.7002 | 0.7628 | 0.3145 | 0.7122 | 0.6944 | 0.4279 |

**k = 2**

| Seq | n | x_n | f_n | i_n | s~_n | o_n | s_n | h_n |
|---|---|---|---|---|---|---|---|---|
| A | 1 | 1.0 | 0.8034 | 0.7202 | -0.7480 | 0.7943 | -0.5387 | -0.3908 |
| A | 2 | 0.5 | 0.7483 | 0.6842 | -0.6822 | 0.7931 | -0.8699 | -0.5562 |
| B | 1 | -1.0 | 0.4674 | 0.7973 | 0.8890 | 0.7213 | 0.7088 | 0.4399 |
| B | 2 | 0.5 | 0.7208 | 0.7965 | 0.1459 | 0.7588 | 0.6271 | 0.4220 |

**k = 3**

| Seq | n | x_n | f_n | i_n | s~_n | o_n | s_n | h_n |
|---|---|---|---|---|---|---|---|---|
| A | 1 | 1.0 | 0.8255 | 0.7500 | -0.5997 | 0.8354 | -0.4497 | -0.3523 |
| A | 2 | 0.5 | 0.7681 | 0.7242 | -0.5161 | 0.8296 | -0.7192 | -0.5114 |
| B | 1 | -1.0 | 0.4795 | 0.8255 | 0.9413 | 0.7581 | 0.7770 | 0.4935 |
| B | 2 | 0.5 | 0.7448 | 0.8261 | 0.5390 | 0.8011 | 1.0241 | 0.6181 |

**k = 4**

| Seq | n | x_n | f_n | i_n | s~_n | o_n | s_n | h_n |
|---|---|---|---|---|---|---|---|---|
| A | 1 | 1.0 | 0.8392 | 0.7872 | -0.8736 | 0.8687 | -0.6877 | -0.5181 |
| A | 2 | 0.5 | 0.7862 | 0.7375 | -0.8781 | 0.8629 | -1.1882 | -0.7162 |
| B | 1 | -1.0 | 0.4877 | 0.8385 | 0.9407 | 0.7787 | 0.7888 | 0.5122 |
| B | 2 | 0.5 | 0.7600 | 0.8518 | 0.2052 | 0.8354 | 0.7743 | 0.5425 |

### Tabla 2. Pérdida y clasificación

| k | z_A | z_B | ŷ_A | ŷ_B | L_A | L_B | L^(k) | ¿A correcta? (ŷ_A>0.5) | ¿B correcta? (ŷ_B<0.5) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.8814 | 0.4469 | 0.7071 | 0.6099 | 0.3466 | 0.9414 | 0.6440 | sí | NO |
| 1 | 0.7369 | -0.2570 | 0.6763 | 0.4361 | 0.3911 | 0.5729 | 0.4820 | sí | sí |
| 2 | 1.1493 | -0.5979 | 0.7594 | 0.3548 | 0.2753 | 0.4382 | 0.3567 | sí | sí |
| 3 | 1.1154 | -1.3824 | 0.7531 | 0.2006 | 0.2835 | 0.2239 | 0.2537 | sí | sí |
| 4 | 1.9066 | -1.3496 | 0.8706 | 0.2059 | 0.1385 | 0.2306 | 0.1846 | sí | sí |

Convergencia: en k=3, L=0.2537 ≥ 0.20 (no cumple); en k=4, L=0.1846 < 0.20 y ŷ_A=0.8706>0.5, ŷ_B=0.2059<0.5 (cumple). Con θ^(0) queda mal clasificada la secuencia **B** (ŷ_B=0.6099 ≥ 0.5); A sí está bien.

### Tabla 3. Trayectoria de los 14 pesos

| Parámetro | k=0 | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| uf | 0.7000 | 0.7286 | 0.7692 | 0.8180 | 0.8508 |
| wf | -0.2000 | -0.1858 | -0.1700 | -0.1491 | -0.1452 |
| bf | 0.5000 | 0.5571 | 0.6385 | 0.7359 | 0.8015 |
| ui | -0.2000 | -0.2249 | -0.2122 | -0.2278 | -0.1696 |
| wi | 0.7000 | 0.7084 | 0.7113 | 0.7015 | 0.6945 |
| bi | 0.9000 | 1.0009 | 1.1574 | 1.3262 | 1.4775 |
| us | -0.5000 | -0.8628 | -1.1928 | -1.2210 | -1.5462 |
| ws | 0.9000 | 1.0119 | 1.1798 | 1.3879 | 1.5291 |
| bs | 0.3000 | 0.3572 | 0.2243 | 0.5283 | 0.1982 |
| uo | 0.1000 | 0.1364 | 0.2000 | 0.2412 | 0.3156 |
| wo | -0.3000 | -0.2692 | -0.2378 | -0.2242 | -0.2090 |
| bo | 0.8000 | 0.9442 | 1.1509 | 1.3834 | 1.5736 |
| v | -1.0000 | -1.3588 | -1.7861 | -2.2114 | -2.5868 |
| c | 0.8000 | 0.3245 | 0.1558 | -0.0155 | 0.0539 |

### Gradiente promedio en k=0 (tarea 2) y actualización (tarea 3)

| Parámetro | ∇L^(0) | θ^(1) = θ^(0) − 3.0·∇L |
|---|---|---|
| uf | -0.0095 | 0.7286 |
| wf | -0.0047 | -0.1858 |
| bf | -0.0190 | 0.5571 |
| ui | 0.0083 | -0.2249 |
| wi | -0.0028 | 0.7084 |
| bi | -0.0336 | 1.0009 |
| us | 0.1209 | -0.8628 |
| ws | -0.0373 | 1.0119 |
| bs | -0.0191 | 0.3572 |
| uo | -0.0121 | 0.1364 |
| wo | -0.0103 | -0.2692 |
| bo | -0.0481 | 0.9442 |
| v | 0.1196 | -1.3588 |
| c | 0.1585 | 0.3245 |

Pasos intermedios de BPTT en k=0 (para comprobar tu mano): δz = ŷ−y; dh2 = δz·v; do2 = dh2·tanh(s2); ds2 = dh2·o2·(1−tanh²(s2)):

- Secuencia A: δz=-0.2929, dh2=0.2929, do2=-0.0338, ds2=0.2041
- Secuencia B: δz=0.6099, dh2=-0.6099, do2=-0.3163, ds2=-0.3036

### Tarea 6. Interpretación (con cifras de los cálculos)

- **¿Cómo evoluciona L?** L^(k) = 0.6440, 0.4820, 0.3567, 0.2537, 0.1846: baja en cada paso (monótona).
- **¿Es monótona la trayectoria de cada peso?** No todos. Monótonos: uf, wf, bf, bi, us, ws, uo, wo, bo, v. No monótonos: ui, wi, bs, c (por ejemplo c: 0.8000, 0.3245, 0.1558, −0.0155, 0.0539). Una pérdida que baja no exige que cada peso baje: el gradiente de cada peso cambia de signo cuando cambia el resto de parámetros.
- **Signo de h2 y papel de v.** En A, h2 es negativo en todo k (−0.0814 en k=0, −0.7162 en k=4); en B es positivo (0.3531 → 0.5425). Como v es negativo (−1.0 → −2.5868), z = v·h2 + c es positivo para A (z_A=1.9066 en k=4) y negativo para B (z_B=−1.3496): v convierte el signo de h2 en el signo del logit y separa las clases; c es solo un desplazamiento.
- **Por qué depende de que s1 llegue a n=2, y el papel de f2.** Las dos secuencias tienen la misma segunda palabra (x2=0.5); lo único que las distingue al llegar a n=2 es lo que arrastra la celda desde n=1. Esa memoria entra por s2 = f2·s1 + i2·s~2, y f2 decide cuánto de s1 se conserva. En k=4: f2 = 0.7862 (A) y 0.7600 (B), s1 = −0.6877 (A) y 0.7888 (B), así que f2·s1 = −0.5406 (A) y +0.5995 (B): es el término que lleva el signo de la primera palabra (great/awful). Una RNN simple debe pasar esa información por h1 a través de W y tanh; la LSTM la conserva casi intacta con la compuerta de olvido cercana a 1. (Interpretación inferida de estos números; el entorno de la tarea no incluye una ablación con f2=0.)

## Ejercicio 2 — Skip-gram word2vec a mano, K* = 6 iteraciones

### Tarea 1. Cota inferior: L_min = ½·ln 2 = 0.3466

Por qué: cat→sleeps y dog→sleeps tienen un solo contexto posible (entropía 0). sleeps tiene dos contextos igual de frecuentes (cat y dog, 0.5 cada uno): entropía = −2·(0.5·ln 0.5) = ln 2 = 0.6931. sleeps es palabra central en 2 de los 4 pares, así que pesa 2/4: L_min = 0.5·ln 2 = 0.3466.

### Tabla 1. Cálculo por iteración (k = 0 … 5; k=6 solo se necesita para los pesos finales)

**k = 0**  (L = 1.1122)

| Par | h | u | ŷ | −ln ŷ_t | e | W2·e |
|---|---|---|---|---|---|---|
| cat→sleeps | (0.2000, -0.3000) | (-0.0400, -0.0700, 0.0900) | (0.3216, 0.3121, 0.3663) | 1.0044 | (0.3216, 0.3121, -0.6337) | (-0.2204, 0.1589) |
| sleeps→cat | (0.3000, 0.1000) | (0.0500, -0.0500, 0.0800) | (0.3407, 0.3083, 0.3511) | 1.0768 | (-0.6593, 0.3083, 0.3511) | (-0.0223, -0.1361) |
| dog→sleeps | (-0.1000, 0.4000) | (0.0700, 0.0600, -0.0700) | (0.3497, 0.3462, 0.3040) | 1.1906 | (0.3497, 0.3462, -0.6960) | (-0.2431, 0.1742) |
| sleeps→dog | (0.3000, 0.1000) | (0.0500, -0.0500, 0.0800) | (0.3407, 0.3083, 0.3511) | 1.1768 | (0.3407, -0.6917, 0.3511) | (0.2777, -0.0361) |

∂L/∂W2 = [[-0.0166, -0.0218, 0.0384], [0.0029, 0.0016, -0.0045]]  ·  ∂L/∂W1 (filas cat, dog, sleeps) = [[-0.0551, 0.0397], [-0.0608, 0.0435], [0.0639, -0.0431]]

**k = 1**  (L = 1.0706)

| Par | h | u | ŷ | −ln ŷ_t | e | W2·e |
|---|---|---|---|---|---|---|
| cat→sleeps | (0.4204, -0.4589) | (-0.0166, -0.0903, 0.0992) | (0.3277, 0.3044, 0.3679) | 0.9999 | (0.3277, 0.3044, -0.6321) | (-0.0725, 0.1420) |
| sleeps→cat | (0.0445, 0.2723) | (0.0587, 0.0204, -0.0158) | (0.3459, 0.3329, 0.3211) | 1.0615 | (-0.6541, 0.3329, 0.3211) | (-0.0992, -0.1185) |
| dog→sleeps | (0.1431, 0.2258) | (0.0663, 0.0050, 0.0025) | (0.3474, 0.3267, 0.3259) | 1.1212 | (0.3474, 0.3267, -0.6741) | (-0.0779, 0.1513) |
| sleeps→dog | (0.0445, 0.2723) | (0.0587, 0.0204, -0.0158) | (0.3459, 0.3329, 0.3211) | 1.0998 | (0.3459, -0.6671, 0.3211) | (0.1798, -0.0235) |

∂L/∂W2 = [[0.0434, 0.04, -0.0834], [-0.039, -0.0392, 0.0782]]  ·  ∂L/∂W1 (filas cat, dog, sleeps) = [[-0.0181, 0.0355], [-0.0195, 0.0378], [0.0201, -0.0355]]

**k = 2**  (L = 0.9335)

| Par | h | u | ŷ | −ln ŷ_t | e | W2·e |
|---|---|---|---|---|---|---|
| cat→sleeps | (0.4928, -0.6009) | (-0.2106, -0.2848, 0.4737) | (0.2557, 0.2374, 0.5069) | 0.6794 | (0.2557, 0.2374, -0.4931) | (-0.3034, 0.3421) |
| sleeps→cat | (-0.0360, 0.4142) | (0.1429, 0.1135, -0.1808) | (0.3711, 0.3604, 0.2685) | 0.9912 | (-0.6289, 0.3604, 0.2685) | (0.0354, -0.2323) |
| dog→sleeps | (0.2209, 0.0746) | (0.0240, -0.0415, 0.0766) | (0.3344, 0.3132, 0.3524) | 1.0429 | (0.3344, 0.3132, -0.6476) | (-0.3987, 0.4491) |
| sleeps→dog | (-0.0360, 0.4142) | (0.1429, 0.1135, -0.1808) | (0.3711, 0.3604, 0.2685) | 1.0206 | (0.3711, -0.6396, 0.2685) | (0.3005, -0.1383) |

∂L/∂W2 = [[0.0523, 0.0491, -0.1014], [-0.0589, -0.0587, 0.1176]]  ·  ∂L/∂W1 (filas cat, dog, sleeps) = [[-0.0758, 0.0855], [-0.0997, 0.1123], [0.084, -0.0926]]

**k = 3**  (L = 0.5531)

| Par | h | u | ŷ | −ln ŷ_t | e | W2·e |
|---|---|---|---|---|---|---|
| cat→sleeps | (0.7962, -0.9430) | (-0.7192, -0.8309, 1.5208) | (0.0886, 0.0792, 0.8322) | 0.1837 | (0.0886, 0.0792, -0.1678) | (-0.2049, 0.2350) |
| sleeps→cat | (-0.3719, 0.7848) | (0.5356, 0.5552, -1.0082) | (0.4477, 0.4566, 0.0956) | 0.8035 | (-0.5523, 0.4566, 0.0956) | (-0.0098, -0.1813) |
| dog→sleeps | (0.6197, -0.3745) | (-0.3514, -0.4723, 0.8727) | (0.1891, 0.1676, 0.6433) | 0.4412 | (0.1891, 0.1676, -0.3567) | (-0.4354, 0.4996) |
| sleeps→dog | (-0.3719, 0.7848) | (0.5356, 0.5552, -1.0082) | (0.4477, 0.4566, 0.0956) | 0.7839 | (0.4477, -0.5434, 0.0956) | (0.2424, -0.0869) |

∂L/∂W2 = [[0.0567, 0.0498, -0.1064], [-0.0591, -0.0514, 0.1105]]  ·  ∂L/∂W1 (filas cat, dog, sleeps) = [[-0.0512, 0.0587], [-0.1089, 0.1249], [0.0582, -0.067]]

**k = 4**  (L = 0.3737)

| Par | h | u | ŷ | −ln ŷ_t | e | W2·e |
|---|---|---|---|---|---|---|
| cat→sleeps | (1.0011, -1.1780) | (-1.4052, -1.4826, 2.8524) | (0.0138, 0.0128, 0.9735) | 0.0269 | (0.0138, 0.0128, -0.0265) | (-0.0494, 0.0547) |
| sleeps→cat | (-0.6045, 1.0529) | (1.1273, 1.1313, -2.1689) | (0.4900, 0.4919, 0.0181) | 0.7134 | (-0.5100, 0.4919, 0.0181) | (-0.0787, -0.1001) |
| dog→sleeps | (1.0551, -0.8741) | (-1.1811, -1.3087, 2.5261) | (0.0235, 0.0207, 0.9559) | 0.0451 | (0.0235, 0.0207, -0.0441) | (-0.0820, 0.0911) |
| sleeps→dog | (-0.6045, 1.0529) | (1.1273, 1.1313, -2.1689) | (0.4900, 0.4919, 0.0181) | 0.7095 | (0.4900, -0.5081, 0.0181) | (0.1460, 0.0251) |

∂L/∂W2 = [[0.0127, 0.0111, -0.0238], [-0.0145, -0.0125, 0.027]]  ·  ∂L/∂W1 (filas cat, dog, sleeps) = [[-0.0124, 0.0137], [-0.0205, 0.0228], [0.0168, -0.0187]]

**k = 5**  (L = 0.3616)

| Par | h | u | ŷ | −ln ŷ_t | e | W2·e |
|---|---|---|---|---|---|---|
| cat→sleeps | (1.0506, -1.2327) | (-1.5964, -1.6618, 3.2218) | (0.0080, 0.0075, 0.9846) | 0.0155 | (0.0080, 0.0075, -0.0154) | (-0.0309, 0.0343) |
| sleeps→cat | (-0.6718, 1.1279) | (1.3177, 1.3144, -2.5409) | (0.4956, 0.4939, 0.0105) | 0.7020 | (-0.5044, 0.4939, 0.0105) | (-0.0880, -0.0896) |
| dog→sleeps | (1.1372, -0.9652) | (-1.4053, -1.5253, 2.9650) | (0.0124, 0.0110, 0.9767) | 0.0236 | (0.0124, 0.0110, -0.0233) | (-0.0467, 0.0519) |
| sleeps→dog | (-0.6718, 1.1279) | (1.3177, 1.3144, -2.5409) | (0.4956, 0.4939, 0.0105) | 0.7053 | (0.4956, -0.5061, 0.0105) | (0.1304, 0.0434) |

∂L/∂W2 = [[0.0071, 0.0071, -0.0142], [-0.0079, -0.0084, 0.0163]]  ·  ∂L/∂W1 (filas cat, dog, sleeps) = [[-0.0077, 0.0086], [-0.0117, 0.013], [0.0106, -0.0116]]

### Tabla 2. Trayectoria de la pérdida y de los embeddings

| k | L^(k) | L^(k) − L_min | W1,11 | W1,12 | W1,21 | W1,22 | W1,31 | W1,32 | cos(cat,dog) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.1122 | 0.7656 | 0.2000 | -0.3000 | -0.1000 | 0.4000 | 0.3000 | 0.1000 | -0.9417 |
| 1 | 1.0706 | 0.7240 | 0.4204 | -0.4589 | 0.1431 | 0.2258 | 0.0445 | 0.2723 | -0.2614 |
| 2 | 0.9335 | 0.5870 | 0.4928 | -0.6009 | 0.2209 | 0.0746 | -0.0360 | 0.4142 | 0.3535 |
| 3 | 0.5531 | 0.2065 | 0.7962 | -0.9430 | 0.6197 | -0.3745 | -0.3719 | 0.7848 | 0.9473 |
| 4 | 0.3737 | 0.0272 | 1.0011 | -1.1780 | 1.0551 | -0.8741 | -0.6045 | 1.0529 | 0.9848 |
| 5 | 0.3616 | 0.0150 | 1.0506 | -1.2327 | 1.1372 | -0.9652 | -0.6718 | 1.1279 | 0.9870 |
| 6 | 0.3569 | 0.0103 | 1.0815 | -1.2670 | 1.1838 | -1.0171 | -0.7142 | 1.1742 | 0.9881 |

### Tabla 3. Iteración de convergencia por peso (|Δ| = |W^(k) − W^(k−1)| < 0.06, primera k ≥ 1)

| Peso | cat 1 | cat 2 | dog 1 | dog 2 | sleeps 1 | sleeps 2 |
|---|---|---|---|---|---|---|
| k*_ij | 5 | 5 | 6 | 6 | 6 | 6 |

K* = max k*_ij = 6. Detalle: cat1: |Δ^(5)|=0.0494; cat2: |Δ^(5)|=0.0547; dog1: |Δ^(6)|=0.0467; dog2: |Δ^(6)|=0.0519; sleeps1: |Δ^(6)|=0.0424; sleeps2: |Δ^(6)|=0.0463. Criterio global: L−L_min = 0.7656, 0.7240, 0.5870, 0.2065, 0.0272, 0.0150, 0.0103 para k=0…6; baja de 0.02 por primera vez en k=5 (0.0150).

### Tarea 6. Verificación con los parámetros finales (k=6)

- Palabra central cat: ŷ(cat, dog, sleeps) = (0.0056, 0.0052, 0.9891)
- Palabra central dog: ŷ(cat, dog, sleeps) = (0.0083, 0.0073, 0.9844)
- Palabra central sleeps: ŷ(cat, dog, sleeps) = (0.4959, 0.4968, 0.0073)

Resultado: P(sleeps|cat)=0.9891 y P(sleeps|dog)=0.9844 (cercanas a 1); P(cat|sleeps)=0.4959 y P(dog|sleeps)=0.4968 (≈0.5). Se cumple lo que pide el enunciado.

### Tarea 7. Interpretación

- **Por qué cat y dog se acercan** (cos = −0.9417 en k=0 → 0.9881 en k=6, observado): ambas palabras reciben la misma señal, 'predice sleeps'. El gradiente que baja a su fila es (W2·e)/M con e casi igual para las dos (el único término distinto es cuál es la palabra central, no el contexto), y W2 es compartido; así ambas filas se mueven en la misma dirección aunque partan en direcciones casi opuestas. Es la hipótesis distribucional: mismo contexto → mismo embedding. Esto es una explicación derivada de la fórmula del gradiente y respaldada por la trayectoria numérica.
- **Por qué L_min > 0 y el gradiente nunca se anula exactamente en cat y dog:** sleeps tiene dos contextos con probabilidad 0.5, y un softmax solo puede igualar 0.5/0.5 en esos pares; esa entropía irreducible suma ½·ln 2 = 0.3466. Para cat y dog, la pérdida −ln ŷ_sleeps solo llega a 0 si ŷ_sleeps = 1, lo cual exige logits infinitos (el softmax nunca da exactamente 1), así que e = ŷ − onehot nunca es exactamente 0 y la fila sigue recibiendo gradiente, cada vez menor.
- **Paso inviable con V≈10^5:** el softmax completo (normalizar sobre todo el vocabulario, y el término W2·e que toca las V columnas) cuesta O(V·N) por par. word2vec lo reemplaza por muestreo negativo (negative sampling) o softmax jerárquico (árbol binario, O(log V)).