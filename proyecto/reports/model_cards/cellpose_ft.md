# Model card: Cellpose cyto2 fine-tuned (servicio `/predict_image`)

Formato adaptado de Mitchell et al. (2019).

**Detalles.**
- `cellpose` 3.1.1.2: modelo `cyto2` ajustado 100 épocas sobre el train de Sartorius (432 imágenes), con lr = 0.005 y AdamW. Tiene 6.6 M parámetros.
- El servicio usa la semilla 0, con diámetro fijo de 19.9 px (diámetro medio de las etiquetas de train), `niter` = 200 y umbrales cellprob = 0 y flujo = 0.4, elegidos en validación (AP_val = 0.257).
- Artefacto: `models/cellpose_cyto2_ft_s0`, versión `cellpose-cyto2-ft-s0`; su hash aparece en `/model_info`.

**Uso previsto.** Segmentar instancias de neuronas en imágenes de contraste de fase del mismo instrumento y protocolo que Sartorius. La salida es un mapa de etiquetas, codificado como RLE por instancia más el conteo.

**Uso no previsto.** Diagnóstico; otros microscopios o modalidades; tipos celulares fuera de cort, shsy5y y astro sin re-validación.

**Métricas (test, 87 imágenes, 3 semillas).**
- AP@[.5:.95] = 0.283 [0.250, 0.319], PQ = 0.518, Dice = 0.716 y AUC de píxel = 0.983.
- DE entre semillas = 0.0015.
- Es el mejor modelo, con diferencia significativa tras Holm frente a todos los demás.

**Métricas por subgrupo (tipo celular).**

| Tipo celular | AP |
|---|---|
| cort | 0.390 |
| shsy5y | 0.214 |
| astro | 0.105 |

El rendimiento en astro es bajo para todos los modelos.

**Errores dominantes.** Borde impreciso (40 % de los errores), omisiones (34 %) y fusiones (16 %).

**Costo.** 0.77 s por imagen en GPU (RTX 3060) y ~7 s en CPU dentro del contenedor. Pico de VRAM: 2.3 GB. 372 GFLOPs por imagen.

**Riesgos y mitigación.**
- El rendimiento cae ante desenfoque y ante tipos celulares no vistos. El experimento de deriva muestra que el monitor detecta el desenfoque antes de que el AP caiga de forma relevante.
- Política propuesta: alertar cuando el puntaje KS del monitor supere el umbral calibrado, y validar con etiquetas tardías antes de reentrenar.
