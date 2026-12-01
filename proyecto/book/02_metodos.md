# Métodos y desviaciones del pre-registro

## Infraestructura común

- **Código:**
  - El paquete `src/tarea3` contiene RLE, métricas de segmentación, estadística, calibración, particiones y texto, con pruebas en `tests/`.
  - Los scripts por modelo están en `seg/` (segmentación) y `scripts/` (NLP, deriva y exportación).
- **Contrato de salida común:** todos los modelos de segmentación producen un mapa de etiquetas de instancias por imagen (`outputs/seg/<modelo>/s<semilla>/pred_test/<id>.npz`). Todos se evalúan con el mismo código (`tarea3.metrics_seg.evaluate_image`), y las métricas quedan por imagen en `metrics_test.csv`. Los modelos de NLP escriben las probabilidades por documento y semilla en un formato único (`outputs/nlp/<modelo>_pred_test.parquet`), incluido DistilBERT.
- **Reproducibilidad:**
  - Semillas fijadas en Python, NumPy y PyTorch.
  - Particiones congeladas en `outputs/seg_splits.csv` (432/87/87) y `outputs/nlp_splits.csv` (1 734/372/372).
  - Un `run.json` por corrida, con hiperparámetros, versiones, tiempos y VRAM.
  - Ejecución sin intervención mediante la cola `seg/cola_seg.ps1`.
- **Hardware:** RTX 3060 Laptop de 6 GB y 15 GB de RAM para segmentación y modelos ligeros; RTX 3050 de 6 GB para DistilBERT.

## Segmentación

| Modelo | Implementación | Entrenamiento | Post-proceso (elegido en validación) |
|---|---|---|---|
| Otsu + watershed | Propio (scikit-image) | Rejilla de 18 combinaciones en validación | Sustracción de fondo, Otsu, h-maxima sobre la EDT |
| U-Net++ | **Propio en Keras 3** (backend PyTorch). Supervisión profunda con 4 cabezas, 3 clases (fondo/célula/borde) y pérdida CE ponderada + Dice suave | HPO Optuna de 4 trials (TPE, semilla 0, poda por mediana) sobre lr, peso del borde y tamaño del recorte; ≤ 60 épocas con paciencia 5 | Watershed sobre 1 − p(interior) con marcadores por h-maxima; rejilla t_fg × h × área mínima |
| Hover-Net | Propio ligero en PyTorch: encoder ResNet34 ImageNet y ramas NP + HV | CE + Dice + MSE + MSGE; ≤ 120 épocas con paciencia 5 | Gradientes Sobel de los mapas H/V + watershed |
| Mask R-CNN Swin-T | MMDetection 3.3, preentrenado en COCO | 12 épocas, AdamW con AMP, imagen ×1.5, *anchors* escala 4, `max_per_img` = 1000 | Umbral de score |
| Cellpose 2.0 | `cellpose` 3.1 | cyto2 generalista (zero-shot) vs fine-tuned 100 épocas | Umbrales de cellprob y de flujo |
| SAM ViT-B | `segment-anything` | Sin fine-tuning | Automático (48×48 puntos); cajas de Mask R-CNN; cajas de la referencia (oráculo) |

Los modelos entrenables usan 3 semillas; los deterministas, 1. Las ablaciones de U-Net++ también usan 3 semillas:
- sin clase borde;
- sin aumentación;
- solo CE (sin el término Dice);
- sin h-maxima, con marcadores por componentes conexas.

Además, con los pesos ya entrenados se hicieron TTA diedral, robustez ante desenfoque, ruido y contraste, LOCO (1 semilla por tipo celular), calibración de píxel y eficiencia.

## NLP

- **Datos:** `outputs/nlp_dedup.parquet` (2 478 documentos después de deduplicar), con partición estratificada.
- **Modelos:**
  - Baselines: clase mayoritaria, TF-IDF + regresión logística y NB-SVM.
  - TF-IDF + XGBoost y FastText supervisado [Joulin et al., 2017].
  - CNN-1D multiescala (k = 2, 3, 4, 5) y BiLSTM con *pooling* (último estado, máx. o atención), ambos en Keras con embeddings Word2Vec [Mikolov et al., 2013] entrenados **solo con train**.
  - DistilBERT con truncamiento cabeza + cola (128 + 382 tokens), *warmup*, decaimiento lineal, precisión mixta y *temperature scaling* ajustado en validación.
- **Entrenamiento:** HPO con Optuna (TPE, semilla 0) sobre validación y 5 semillas por modelo final. Para evaluar en test, los modelos ligeros se reentrenan con train + val (`scripts/nlp_ligeros.py`).

## Estadística

- **Unidad de análisis:** imagen en segmentación (87 de test) y documento en NLP (372).
- **Intervalos:** IC 95 % por bootstrap percentil con 10 000 remuestreos sobre las unidades (2 000 para el F1 macro, que no se vectoriza).
- **Segmentación:**
  - Friedman + Wilcoxon pareado [Demšar, 2006] con corrección de Holm.
  - Tamaños de efecto: d de Cohen pareado y δ de Cliff.
  - Diagrama de diferencia crítica de Nemenyi [Demšar, 2006].
  - Modelo mixto `AP ~ modelo + (1 | sample_id)` para descartar que las conclusiones se deban a la correlación intra-placa.
- **NLP:** McNemar exacto sobre la predicción por consenso de semillas y t corregida de Nadeau–Bengio [Nadeau y Bengio, 2003] sobre el F1 por semilla, ambos con Holm.
- **Efecto mínimo relevante:** δ = 0.03 en ambos dominios.

## Desviaciones del pre-registro (declaradas)

1. **Presupuesto en épocas y no en minutos.** La GPU compartida hacía irreproducibles los topes por tiempo. Un primer HPO quedó contaminado por contención de GPU; se descartó y se repitió desde cero.
2. **U-Net++ con 16 filtros base y sin encoder ImageNet.** Con 32 filtros, Keras sobre PyTorch necesita unos 7 GB y desborda la memoria de la GPU (15 veces más lento). **H1 no se contrasta:** no hubo variante preentrenada ni curva de fracción de datos.
3. **HPO solo para U-Net++** (4 trials). Hover-Net, Mask R-CNN y Cellpose usan configuraciones fijas, tomadas de la literatura y del EDA. El presupuesto de HPO, por tanto, no es idéntico entre modelos de segmentación.
4. **Ablaciones reducidas** a 4 factores binarios sobre U-Net++. Quedaron fuera la resolución, el preentrenamiento y la fracción de datos.
5. **Cellpose fine-tuned con épocas fijas (100)**, sin *early stopping*: la librería no lo expone.
6. **SAM:** la variante con cajas de la referencia es un oráculo, no comparable. Las cajas «del mejor detector» vienen de Mask R-CNN s0.
7. **Mask R-CNN s0** sufrió una degradación transitoria de velocidad (~3 s/iter por desbordamiento de VRAM). Se reanudó desde el checkpoint de la época 3 con el mismo optimizador y scheduler. La configuración es idéntica en las 3 semillas. Su latencia en `eficiencia.csv` (2.8 s/imagen) está inflada; la de s2 es de 0.26 s/imagen.
8. **NLP:** 10 trials en lugar de 20 y **sin validación anidada**, por el plazo de entrega. Los modelos ligeros se comparan con un HPO sobre un único split de validación, lo que introduce un sesgo optimista común a todos.
9. **FastText** requirió corregir una incompatibilidad de la librería con NumPy 2 (`np.array(copy=False)` → `np.asarray`) en el entorno. El modelo no cambia.
10. **Calibración de píxel** solo para U-Net++, porque es el único con mapas de probabilidad regenerables a partir de pesos guardados. Para Mask R-CNN, Otsu y SAM no hay mapa de probabilidad natural y el AUC se declara no aplicable.
11. **Lectura de imágenes con `cv2.imdecode`**, por rutas con caracteres no ASCII. Es equivalente a `cv2.imread`.
12. **BiLSTM con *pooling* por atención:** la implementación original de `nlp_ligeros.py` fallaba en Keras 3, porque la máscara de *padding* (B, T) no se difunde a los puntajes de atención (B, T, 1). Se sustituyó por una capa equivalente que aplica la máscara explícitamente antes del softmax. Las variantes «último estado» y «máx.» no cambian.
13. **Atajo del título en el EDA de NLP:** el filtro `len(p) > 2` excluía «hr» y daba 0 % para HR. Se corrigió (palabras de 2 letras como palabra completa) y la fracción global pasa de 0.629 a 0.673.
