# Segmentación (Sartorius): scripts y cola

Versión «ligera» de la parte de segmentación de la Tarea 3 (sección 4.8). Todo se ejecuta desde esta carpeta.

## Entornos
- `t3_seg` (nuevo): Python 3.11, torch 2.6 + CUDA 12.4, Keras 3.15 (`KERAS_BACKEND=torch`), cellpose 3.1.1.2,
  segment-anything 1.0, optuna, scikit-image, scikit-learn. Todo salvo Mask R-CNN y toda la evaluación.
- `wdsd_mmdet` (existente, sin modificar): mmdet 3.3 / mmcv 2.1 / torch 2.1 cu121. Solo Mask R-CNN (entrenar e inferir);
  su evaluación se hace en `t3_seg` con `evaluar.py`.

## Datos
`TAREA3_DATA = Tareas/3/sartorious/data` (no versionado), con `sartorius/train/` (las 606 PNG de `train_606.zip`) y
`sartorius/train.csv`. `common.build_cache()` guarda imagen (uint8) y mapa de etiquetas (uint16) por imagen en
`sartorious/data/cache/`. Split fijo: `proyecto/outputs/seg_splits.csv` (432/87/87).

## Scripts
| Script | Modelo |
|---|---|
| `m01_otsu_watershed.py` | Baseline Otsu adaptativo + watershed (CPU) |
| `m02_unetpp.py` | U-Net++ propio en Keras 3 (HPO, 3 semillas y ablaciones) |
| `m03_cellpose.py` | Cellpose cyto2 zero-shot y fine-tuned |
| `m04_hovernet.py` | Hover-Net ligero propio (PyTorch) |
| `m05_maskrcnn.py` | Mask R-CNN Swin-T (mmdet, entorno `wdsd_mmdet`) |
| `m06_sam.py` | SAM ViT-B: automático, cajas GT (oráculo) y cajas del detector |
| `m07_extras.py` | LOCO, robustez, TTA + incertidumbre, eficiencia |
| `evaluar.py` | Evaluación de corridas hechas en otro entorno y `resumen.csv` |
| `common.py`, `post.py` | Datos, formato de salida, evaluación, post-proceso |

## Cola
`powershell -ExecutionPolicy Bypass -File cola_seg.ps1` ejecuta en orden las tareas de `cola_tareas.txt`, con un log por
tarea en `logs/`, y marca `cola_estado/<id>.ok|.fail`. Si una tarea falla, se reintenta una vez y la cola sigue.
Para repetir una tarea, borra su `.ok`/`.fail`.

## Salidas (formato común)
`proyecto/outputs/seg/<modelo>/s<semilla>/`:
- `pred_test/<image_id>.npz`: `lbl` (uint16, instancias) y, si el modelo lo da, `scores` (score de la instancia k en `scores[k-1]`).
- `metrics_test.csv`: una fila por imagen (`evaluate_image` + `cell_type` + `count_abs_err`).
- `run.json`: hiperparámetros, post-proceso elegido en val, AP en val, tiempos, VRAM pico, parámetros, versiones y curvas.

Además, `outputs/seg/resumen.csv` (modelo × semilla × medias, con IC bootstrap 95 % de AP, PQ, AJI y Dice, y AP por tipo
celular) y `outputs/seg/<modelo>/hpo/` (trials de Optuna). Los pesos van a `Tareas/3/salidas/seg_pesos/` (no versionado).

## Decisiones y desviaciones del preregistro
1. **Presupuesto en épocas, no en minutos.** U-Net++: HPO de 4 trials (Optuna TPE, semilla 0, MedianPruner) con 15 épocas
   de 100 pasos (~14 min sin competencia, dentro de los ≤ 15 min preregistrados). Final: hasta 60 épocas con early stopping
   (paciencia 5). Se mide en épocas para que una pausa del PC no cambie el resultado. Hay topes en minutos solo como seguridad.
2. **U-Net++ con 16 filtros base** (no 32): con Keras 3 sobre torch, 32 filtros piden ~7 GB y no caben en la GPU de 6 GB.
   Sin encoder ImageNet, así que **H1 no se contrasta** (U-Net++ preentrenado vs desde cero al 25 %).
3. **HPO solo para U-Net++.** Cellpose, Mask R-CNN y Hover-Net usan configuraciones fijas de la literatura o de la librería
   (preregistrado: 4 trials por modelo entrenable).
4. **Ablaciones** (U-Net++, 3 semillas, un factor a la vez): sin clase borde, sin aumentación, pérdida CE vs CE + Dice y
   sin h-maxima. Esta última es el mismo modelo con otro post-proceso. No se hacen las de resolución, preentrenamiento ni
   fracción de datos.
5. **Cellpose**: fine-tuning con número fijo de épocas (sin early stopping). Zero-shot con diámetro estimado por su
   SizeModel. Umbrales cellprob/flow ajustados en val.
6. **SAM**: la variante con cajas GT es un oráculo (cota superior), no comparable. Las cajas «del mejor detector» son las de
   Mask R-CNN s0 (el único detector).
7. **Modelos deterministas** (Otsu, Cellpose zero-shot, SAM): una sola corrida (s0).
8. Todo el post-proceso (umbrales, h, área mínima, score) se elige en **val**; test se evalúa una sola vez por modelo.
9. `cv2.imread` falla en Windows con rutas no ASCII («Maestría»), así que las imágenes se leen con `cv2.imdecode`, que es
   equivalente.
10. **Mask R-CNN, orden de las semillas**: en la primera corrida el entrenamiento se degradó a ~3 s/iter (la VRAM llegó a
    6–7.6 GB y se desbordó a memoria compartida). Se detuvo y se reanudó desde el checkpoint de la época 3 (mmengine
    `resume`, mismo estado de optimizador y scheduler); tras reanudar volvió a ~0.46 s/iter. Por precaución las semillas 1 y 2
    se movieron al final de la cola. La configuración es la misma para las tres semillas.
