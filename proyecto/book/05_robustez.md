# Robustez, calibración, incertidumbre, explicabilidad y equidad

## Segmentación

### Cambio de dominio: leave-one-cell-type-out (U-Net++, 1 semilla por tipo)

Se entrena U-Net++ sin un tipo celular (ni en train ni en validación) y se evalúa en test (`outputs/seg/extras/log_loco.txt`):

| Tipo excluido | AP en el tipo excluido | AP del modelo completo en ese tipo | AP en los tipos vistos |
|---|---|---|---|
| astro | 0.022 | 0.071 | 0.278 |
| shsy5y | 0.033 | 0.130 | 0.253 |
| cort | 0.114 | 0.321 | 0.126 |

- La generalización a un tipo celular no visto es pobre: el AP cae entre un 65 % y un 75 % respecto al modelo que sí lo vio.
- En astro (células grandes, de forma irregular y con prolongaciones) y en shsy5y (pequeñas y densas), el modelo casi no transfiere.
- Quitar cort, el tipo con más imágenes, degrada también los tipos vistos (0.126). Con menos datos, el modelo no aprende bien ni siquiera los tipos que sí vio.
- **Implicación para el despliegue:** un tipo celular nuevo exige re-anotar y reentrenar; el modelo no sirve sin cambios.

### Perturbaciones sintéticas (U-Net++, 3 semillas, mismo post-proceso)

| Perturbación | AP | Δ frente a sin perturbar (0.218) |
|---|---|---|
| Contraste ×0.6 | 0.218 | 0.000 |
| Ruido gaussiano, sd = 10 | 0.183 | −0.035 |
| Desenfoque gaussiano, σ = 2 | 0.019 | −0.199 |

En el experimento de deriva, la curva de degradación por desenfoque con severidad creciente da un AP de 0.224, 0.222, 0.199, 0.147, 0.044 y 0.016 para σ = 0, 0.3, 0.6, 0.9, 1.5 y 2.1. El modelo es invariante al contraste (normaliza por imagen) y moderadamente sensible al ruido, pero **colapsa con un desenfoque de σ ≥ 1.5 px**. Los bordes de 1–2 px que separan células en contacto desaparecen, y el watershed fusiona instancias. El 5 % de las imágenes reales ya está desenfocado, de modo que este es el riesgo operativo principal.

### TTA e incertidumbre

- **Efecto de la TTA:** la TTA diedral (8 transformaciones) mejora el AP en +0.003 [+0.001, +0.005] (p_Holm = 0.005), una mejora estadísticamente clara pero prácticamente irrelevante (< δ).
- **La incertidumbre predice el error:** la entropía predictiva media por imagen tiene una correlación de Spearman con el AP por imagen de −0.80, −0.75 y −0.80 en las tres semillas (p < 10⁻¹⁶). Una política de revisión humana que derive las imágenes de mayor entropía concentraría los peores casos.

### Calibración de píxel (U-Net++, 3 semillas; `seg/calibracion.py`)

| | ECE (15 bins) | Brier | NLL | Exactitud de píxel |
|---|---|---|---|---|
| Sin calibrar | 0.020 [0.015, 0.024] | 0.0367 | 0.124 | 0.950 |
| Temperatura ajustada en validación [Guo et al., 2017] | 0.019 [0.015, 0.022] | 0.0360 | 0.122 | 0.950 |

- La temperatura óptima es T ≈ 1.17 en las tres semillas: una sobreconfianza leve.
- La calibración mejora el ECE solo marginalmente porque el modelo ya está bien calibrado a nivel de píxel. Es coherente con un entrenamiento con CE más Dice y *early stopping*.
- La exactitud no cambia, como predice la teoría (sección 4.8.23, punto 5).
- Diagrama de confiabilidad: `book/figures/seg_calibracion_unetpp.png`.

### Explicabilidad

No se hizo Grad-CAM (falta de tiempo). En su lugar, la explicación de los errores se apoya en evidencia causal verificable:
- **Ablaciones:** sin clase borde, aumentan las fusiones y el AP baja 0.021.
- **Taxonomía de errores por modelo:** omisiones en Mask R-CNN, falsos positivos en SAM.
- **Curva de desenfoque:** confirma que la separación depende de bordes finos.

## NLP

### Atajos: el título del cargo

| Modelo | Documento completo | Sin las primeras 8 palabras | Solo las primeras 8 palabras |
|---|---|---|---|
| TF-IDF + LR | 0.619 | 0.596 | **0.641** |
| NB-SVM (servido) | 0.774 | 0.748 | 0.300 |

Valores de F1 macro en test, evaluando el modelo ya entrenado sin reentrenar. Para TF-IDF + LR, las cifras vienen de la primera corrida de `nlp_analisis.py` y del experimento de deriva con TF-IDF + LR como modelo servido; ver el capítulo de MLOps.

- **TF-IDF + LR aprendió el atajo:** con solo el título clasifica mejor que con la hoja de vida completa.
- **NB-SVM usa el contenido:** pierde solo 0.026 de F1 sin el título, y con solo el título cae a 0.300.
- **BiLSTM y CNN:** el HPO eligió secuencias de 50 y 100 tokens (solo el encabezado), así que en la práctica dependen del título por construcción.
- **DistilBERT:** no se pudo auditar, porque sus pesos no estaban disponibles en la máquina de evaluación. Su truncamiento cabeza + cola conserva el título.
- **Recomendación:** entrenar con el título enmascarado o evaluar con él enmascarado como prueba de regresión.

### Perturbaciones (modelo servido, experimento de deriva)

- **Ruido de vocabulario** (fracción α de palabras reemplazadas por tokens desconocidos): el F1 pasa de 0.774 a 0.738 (α = 0.2), 0.656 (0.5) y 0.526 (0.7).
- **Truncamiento** (se conserva la fracción 1 − α inicial): 0.773 (α = 0.3), 0.741 (0.5) y 0.698 (0.7).
- **Robustez gradual:** el modelo resiste pérdidas moderadas de texto.
- **Tipografía y sinónimos:** no se probaron los errores tipográficos ni la paráfrasis tipo CheckList.

### Calibración (H5)

- DistilBERT, con la temperatura ajustada en validación, tiene ECE = 0.060. Sin calibrar, el ECE es 0.076 (probabilidades recuperadas como softmax(T · log p)).
- T está entre 0.92 y 0.96 en las 5 semillas: el modelo es levemente **sub**confiado, al contrario de lo que suponía H5.
- La exactitud es idéntica antes y después. H5 se refuta: no había sobreconfianza, y la reducción del ECE (21 %) no llega a la mitad.
- NB-SVM (ECE 0.095) y XGBoost (0.168) son los peor calibrados entre los modelos competitivos. Para un uso de apoyo con derivación por baja confianza, convendría ajustarles temperatura o calibración isotónica en validación (no realizado).

### Equidad (contexto de reclutamiento)

- **Prueba contrafactual sobre el modelo servido:** se intercambiaron pronombres y tratamientos (he ↔ she, his ↔ her, him ↔ her, mr ↔ ms) en los 16 documentos de test que los contienen. Ninguna etiqueta cambió, y el cambio medio de la probabilidad máxima fue de 0.0004.
- **Limitaciones:** la prueba tiene poder bajo (16 documentos, por la anonimización). No hay atributos protegidos ni *proxies* fiables etiquetados, así que no se calculan la paridad demográfica, la igualdad de oportunidades ni la regla de 4/5 por subgrupo. Tampoco se probaron nombres propios (el texto los anonimiza) ni marcadores de edad o nacionalidad.
- **Discusión normativa:** ver la discusión final.

### Clasificación selectiva

No se construyó la curva de riesgo-cobertura. La incertidumbre por documento (entropía de la predicción) es una de las señales del monitor de deriva.
