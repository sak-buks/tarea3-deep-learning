# Pre-registro del protocolo experimental

**Estado:** congelado con la etiqueta git `prereg` antes de entrenar cualquier modelo final (sección 4.8.22).
Toda desviación posterior se declara en el capítulo «Desviaciones del pre-registro».

## Contexto de presupuesto (declarado antes de experimentar)

Hardware disponible: una RTX 3060 Laptop (6 GB) durante ~18 h continuas (29-nov 23:59 a 30-nov ~18:00, hora Colombia),
una RTX 3050 durante ~8 h (≈ 2.2 veces más lenta), y CPU (4 núcleos) para todo lo que no requiere GPU.
El protocolo completo del enunciado (HPO amplio, 5-fold para modelos pesados, curvas de aprendizaje para todos)
requeriría unas 150–260 h de GPU. Se pre-registra, por tanto, un **protocolo reducido** con presupuesto idéntico
entre modelos comparables; lo que queda fuera se declara como limitación, no se omite en silencio.

## Tabla de pre-registro

| Elemento | Segmentación (Sartorius) | NLP (Jarvis: hojas de vida) |
|---|---|---|
| Unidad de análisis | Imagen | Documento (test) y fold (CV de modelos ligeros) |
| Métrica primaria | AP@[0.5:0.95] estilo Sartorius, por imagen | F1 macro |
| Métricas secundarias (lista cerrada) | AP50, AP75, PQ, SQ, RQ, AJI, P/R/F1 por instancia, MAE del conteo, Dice, IoU, precisión y recall de píxel, HD95, F1 de borde, AUC-ROC, AUC-PR y balanced accuracy de píxel (cuando el modelo da probabilidades) | Accuracy, precisión, recall, F1 micro y ponderado, MCC, balanced accuracy, ROC-AUC y PR-AUC (OvR macro), log-loss, Brier, ECE |
| Particiones | 70/15/15 agrupado por `sample_id`, estratificado por tipo celular (StratifiedGroupKFold, semilla 42) | Deduplicación exacta y MinHash/LSH (Jaccard ≥ 0.8) **antes** de dividir; 70/15/15 estratificado por categoría (semilla 42) |
| Test sellado | Se evalúa una sola vez por modelo final; umbrales y post-procesamiento solo en validación | Ídem |
| Efecto mínimo relevante δ | 0.03 de AP (≈ 10 % relativo de un AP típico de 0.3 en esta competencia; diferencias menores no cambian una decisión de uso) | 0.03 de F1 macro (≈ 1 documento de cada 33 mejor clasificado) |
| Semillas | 3 por modelo pesado (todos los de segmentación) | 5 para modelos ligeros y para DistilBERT |
| Presupuesto HPO | 4 trials de Optuna (TPE, semilla 0, MedianPruner) por modelo entrenable, ≤ 15 min de GPU por trial | 20 trials por modelo ligero (TF-IDF+LR, NB-SVM, XGBoost, FastText, BiLSTM, CNN-1D); 4 trials para DistilBERT |
| Criterio de parada | Early stopping en validación, paciencia 5 épocas, tope declarado por modelo | Early stopping en validación, paciencia 3 |
| Pruebas | Wilcoxon pareado por imagen; Friedman + Wilcoxon-Holm; Cliff y d de Cohen pareado; modelo mixto con intercepto aleatorio por `sample_id` | McNemar exacto y t corregida de Nadeau–Bengio; Friedman + Holm sobre folds; IC bootstrap (10 000) |
| α | 0.05 con corrección de Holm | 0.05 con corrección de Holm |

## Hipótesis refinadas (criterio de refutación numérico)

- **H1.** Con 25 % del train, el U-Net++ con encoder preentrenado en ImageNet supera al U-Net++ desde cero en AP; la brecha se reduce al 100 %. *Se refuta* si el IC 95 % de la diferencia en AP al 25 % incluye 0. (Se contrasta solo con U-Net++, no con los cinco modelos: desviación de presupuesto declarada.)
- **H2.** AUC-ROC y balanced accuracy de píxel saturan (> 0.95) sin discriminar entre modelos, mientras AP@[.5:.95] sí discrimina. *Se refuta* si la correlación de Spearman entre los rankings por AUC y por AP es > 0.9.
- **H3.** El ranking de modelos cambia al estratificar por tipo celular. *Se refuta* si el orden por AP medio es idéntico en cort, shsy5y y astro.
- **H4.** La diferencia de F1 macro entre DistilBERT y TF-IDF + XGBoost no es significativa tras Holm (H0 explícita: diferencia = 0). *Se refuta* si p_Holm < 0.05 **y** |diferencia| ≥ δ.
- **H5.** El fine-tuning deja a DistilBERT sobreconfiado (ECE en test > 0.05) y el temperature scaling ajustado en validación reduce el ECE al menos a la mitad sin cambiar la exactitud. *Se refuta* si el ECE sin calibrar es ≤ 0.05 o si la calibración no lo reduce a la mitad.

## Modelos

Segmentación: (0) Otsu adaptativo + watershed; (1) Mask R-CNN con backbone Swin-T + FPN (MMDetection), máximo de detecciones derivado del conteo del EDA; (2) Hover-Net (ramas NP + HV, pérdidas BCE+Dice y MSE+MSGE, watershed con gradientes H/V; implementación propia ligera); (3) U-Net++ propio en Keras 3 (backend PyTorch, por falta de TensorFlow con GPU en Windows) con supervisión profunda, objetivo de 3 clases (fondo/célula/borde) y watershed por h-maxima; (4) Cellpose 2.0, generalista `cyto2` vs fine-tuned; (5) SAM ViT-B (a) cero-shot con generador automático y (b) con prompts de caja del mejor detector. El fine-tuning de SAM (c) queda fuera del presupuesto.

NLP: (0) clase mayoritaria, TF-IDF + regresión logística, NB-SVM; (1) DistilBERT (fine-tuning con warmup, decaimiento lineal, precisión mixta, truncamiento cabeza+cola a 512 tokens); (2) Word2Vec (entrenado solo con train) + BiLSTM propio en Keras; (3) CNN-1D multiescala (k = 2, 3, 4, 5); (4) TF-IDF + XGBoost; (5) FastText supervisado.

## Ablaciones (U-Net++, 3 semillas, un factor a la vez)

Resolución (recorte 256 / 512 / nativa con padding), augmentation (ninguna / geométrica / + fotométrica / + elástica), pérdida (BCE / Dice / BCE+Dice / focal), preentrenamiento (desde cero / ImageNet), fracción de datos (10 / 25 / 50 / 100 %). Análisis con modelo mixto.

## Lo que se declara fuera del presupuesto desde ahora

5-fold de modelos pesados; HPO amplio; curvas de eficiencia de datos para modelos distintos de U-Net++; fine-tuning de SAM; preentrenamiento en microscopía; anotación de ruido con dos anotadores (un solo revisor). Las extensiones avanzadas (opcionales) no se realizan.
