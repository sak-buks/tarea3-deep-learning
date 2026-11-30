# Resultados: clasificación de hojas de vida

Todas las cifras son de **test** (372 documentos, los mismos para todos los modelos, verificado por ID). Las columnas de métricas dan la media ± DE entre semillas. El IC 95 % es por bootstrap sobre documentos, calculado con la predicción por consenso (probabilidades promediadas entre semillas). Fuentes: `outputs/nlp/analisis/` (generado por `scripts/nlp_analisis.py`) y `outputs/nlp/*_resumen.json`.

## Tabla principal

| Modelo | Semillas | F1 macro | F1 macro, consenso [IC 95 %] | Accuracy | MCC | PR-AUC | ECE | F1 val (HPO) |
|---|---|---|---|---|---|---|---|---|
| DistilBERT | 5 | **0.794 ± 0.006** | **0.798 [0.764, 0.841]** | 0.862 | 0.856 | 0.853 | 0.060 | 0.761 |
| NB-SVM | 5* | 0.774 | 0.774 [0.712, 0.817] | 0.809 | 0.801 | 0.829 | 0.095 | 0.715 |
| BiLSTM (Word2Vec) | 5 | 0.720 ± 0.015 | 0.720 [0.681, 0.760] | 0.769 | 0.759 | 0.770 | 0.058 | 0.666 |
| TF-IDF + XGBoost | 5 | 0.692 ± 0.016 | 0.687 [0.633, 0.732] | 0.744 | 0.732 | 0.790 | 0.168 | 0.716 |
| CNN-1D (Word2Vec) | 5 | 0.657 ± 0.015 | 0.688 [0.640, 0.732] | 0.732 | 0.721 | 0.737 | 0.060 | 0.651 |
| TF-IDF + LR | 5* | 0.619 | 0.619 [0.564, 0.663] | 0.672 | 0.659 | 0.716 | 0.292 | 0.580 |
| FastText | 5 | 0.453 ± 0.001 | 0.455 [0.405, 0.498] | 0.516 | 0.495 | 0.496 | 0.115 | 0.399 |
| Clase mayoritaria | 1 | 0.004 | 0.004 | 0.048 | 0.000 | 0.042 | 0.952 | — |

\* Modelos deterministas (solver convexo): las 5 semillas dan resultados idénticos. Su incertidumbre es solo la del muestreo de documentos.

Configuraciones elegidas por el HPO (10 trials, `*_resumen.json`):
- **BiLSTM:** 1 capa de 64 unidades, *pooling* máx., secuencia de 50 tokens, embedding Skip-gram de 200 dimensiones, dropout 0.5, lr = 0.003. Tiene 6.1 M parámetros, y la cobertura de Word2Vec sobre el vocabulario es del 100 %, porque se entrena con el mismo train.
- **CNN-1D:** 128 filtros por tamaño (k = 2, 3, 4, 5), secuencia de 100 tokens y embedding Skip-gram de 100 dimensiones.
- **XGBoost:** 100 árboles de profundidad 3, lr = 0.03, 10 000 rasgos.
- **NB-SVM:** C = 0.71, bigramas, min_df = 4.

## Inferencia estadística

- **Diferencias globales:** la prueba de Friedman sobre la corrección por documento de los 7 modelos (sin la clase mayoritaria) da p = 4 × 10⁻⁵⁰. Rangos medios (1 = mejor):

  | Modelo | Rango medio |
  |---|---|
  | DistilBERT | 3.55 |
  | NB-SVM | 3.75 |
  | BiLSTM | 3.83 |
  | CNN-1D | 3.92 |
  | XGBoost | 3.97 |
  | TF-IDF + LR | 4.23 |
  | FastText | 4.76 |

- **DistilBERT vs NB-SVM:** ΔF1 = +0.020, p_Holm = 0.025 en McNemar y 0.014 en Nadeau–Bengio. Es significativa pero **por debajo de δ = 0.03**: prácticamente equivalentes.
- **H4 (DistilBERT vs TF-IDF + XGBoost): refutada.** ΔF1 = +0.102, por encima de δ, con p_Holm = 3 × 10⁻⁷ en McNemar y 0.004 en Nadeau–Bengio. La hipótesis nula pre-registrada (que no difieren) se rechaza.
- **El grupo intermedio no se separa con McNemar:**
  - BiLSTM vs XGBoost: p_Holm = 0.53.
  - BiLSTM vs CNN: p_Holm = 0.70.
  - XGBoost vs CNN: p_Holm = 0.57.
  - Con Nadeau–Bengio, BiLSTM supera a la CNN (p_Holm = 0.011) pero no a XGBoost (0.23).
- **NB-SVM vs BiLSTM:** ΔF1 = +0.054, por encima de δ. Es significativa con Nadeau–Bengio (p_Holm = 0.022) pero no con McNemar (0.77). Las pruebas discrepan porque McNemar compara la exactitud (no el F1 macro) del consenso, y los aciertos de los dos modelos se reparten distinto entre clases.

## Análisis

- **Un transformer frente a baselines fuertes (RQ5):**
  - Controlando las semillas, DistilBERT gana a todos. Pero el mejor modelo clásico (NB-SVM) queda a +0.02, por debajo del efecto mínimo relevante, con un costo mucho menor: 65 s de HPO + 8 s de ajuste en CPU, frente a ~36 min de GPU.
  - La pregunta «¿justifica su costo?» se responde con un **no en rendimiento**, aunque DistilBERT sí está mejor calibrado (ECE 0.060 frente a 0.095).
  - TF-IDF + XGBoost, el baseline que nombraba H4, es un mal punto de comparación en este problema: los árboles poco profundos sobre 10 000 rasgos TF-IDF pierden frente a modelos lineales con n-gramas.
- **Los modelos secuenciales ven poco del documento:**
  - El HPO eligió secuencias de 50 tokens (BiLSTM) y 100 (CNN), frente a una mediana de 757 palabras por documento. Ven solo el encabezado, donde está el cargo.
  - Que el BiLSTM alcance 0.720 con 50 tokens es otra evidencia del atajo del título.
  - Las secuencias de la rejilla obligatoria (50 y 100) fueron justificadas por el enunciado, no por el percentil del EDA, que sugeriría ≥ 1 400 palabras.
- **FastText rinde mal:** 0.453, con HPO sobre lr, épocas, n-gramas y dimensión. Con 1 734 documentos largos y 24 clases, el promedio de embeddings de FastText diluye la señal discriminativa que NB-SVM sí captura con pesos por n-grama.
- **Calibración:** los modelos neuronales con *early stopping* (BiLSTM, CNN, DistilBERT) tienen ECE ≈ 0.06. Los modelos TF-IDF están peor calibrados (XGBoost 0.168, LR 0.292).
- **Errores sistemáticos:** la matriz de confusión del mejor modelo (`book/figures/nlp_confusion.png`) concentra los errores en las mismas parejas que el *confident learning* marcó como sospechosas (ADVOCATE↔HEALTHCARE, CONSULTANT↔IT, ENGINEERING↔IT). Esto indica que parte del error es ambigüedad de las categorías, no fallo del modelo.

## Desviaciones que afectan a esta comparación

- Se usaron 10 trials de HPO en lugar de 20 y no hubo validación anidada (desviación 8). El F1 de validación del HPO es optimista para todos los modelos por igual.
- DistilBERT tuvo 4 trials de HPO frente a 10 de los modelos ligeros, así que el presupuesto de HPO no es idéntico; la desventaja es para DistilBERT.
- No se compararon por familia de modelos los tres niveles de preprocesamiento (mínimo, estándar, agresivo) que pide el enunciado. Los modelos ligeros usan la limpieza estándar y DistilBERT el texto mínimo.
