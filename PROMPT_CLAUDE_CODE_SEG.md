# Prompt para Claude Code (PC de Ivan, RTX 3060 Laptop 6 GB, Windows)

Pega todo lo de abajo en Claude Code, abierto en la carpeta `Tareas\3`.

---

Eres responsable de la parte de SEGMENTACIÓN de la Tarea 3 de Deep Learning (sección 4.8 del curso, proyecto integrador). Entrega: lunes 30 nov 23:59. Es una versión "ligera" declarada como limitación. Tú escribes, pruebas y dejas corriendo todo el código. No hagas commits ni push sin que yo lo pida, y no agregues trailers Co-Authored-By.

## Ventana de cómputo (no negociable)
- Ahora y hasta las 23:59: solo instalar entornos, escribir scripts y hacer pruebas cortas (≤5 min de GPU cada una). Yo estoy usando el PC.
- De 23:59 a ~18:00 del lunes (~18 h): GPU libre. Deja UNA cola (`cola_seg.ps1`) que corra todo sin intervención, en orden de prioridad, con un log por corrida, que reanude o salte lo ya hecho y que no se caiga si un modelo falla.
- Ya hay entornos conda de un proyecto anterior (p. ej. `wdsd_mmdet` con mmdetection). Reutilízalos si sirven; si no, crea `t3_seg`.
- Usa Keras 3 con `KERAS_BACKEND=torch` (TensorFlow no tiene GPU en Windows).

## Datos (ya están en esta carpeta)
- `sartorious\train.csv.zip`, y `sartorious\train_606.zip` con las 606 imágenes anotadas de 704×520. El zip `train.zip` trae 2,578 PNG, pero solo 606 están en train.csv. Usa estas 606.
- `proyecto\src\tarea3\`: utilidades ya probadas. Úsalas, no las reescribas:
  - `rle.py`: decodificar y codificar RLE
  - `data_seg.py`: la variable de entorno `TAREA3_DATA` apunta a la carpeta que contiene `sartorius\train\` y `sartorius\train.csv`
  - `metrics_seg.py`: Dice, IoU, AP@0.5, sartorius_score (mAP 0.5:0.95), PQ, AJI, HD95, boundary F1, taxonomía de errores, `evaluate_image`
  - `stats.py`: bootstrap, Cliff's delta, Holm, Friedman y diferencia crítica
  - `calib.py`
- `proyecto\outputs\seg_splits.csv`: split FIJO por sample_id, estratificado por tipo celular, 432/87/87 (train/val/test). No lo cambies.
- `proyecto\book\00_preregistro.md`: preregistro. Respétalo y anota cualquier desviación.

## Datos clave de la EDA (para decidir el diseño)
- Instancias por imagen: shsy5y 337, astro 80, cort 34.
- 61% de las instancias son menores de 16² px (área mediana 215 px): usar resolución nativa o un recorte de 512, y FPN con stride 4.
- Mucho contacto entre células (shsy5y 80%, astro 91%).
- Hay hasta ~800 instancias por imagen, así que max detecciones ≥ 800.

## Modelos (en orden de prioridad para la cola)
1. Baseline Otsu + watershed (CPU; puede correr ya).
2. U-Net++ en Keras (implementación propia): 3 clases (fondo, interior, borde) y post-proceso con h-maxima + watershed.
   - HPO: 4 trials de ≤15 min sobre val.
   - Luego 3 semillas con la mejor configuración.
3. Cellpose 2.0: `cyto2` zero-shot vs fine-tuned sobre train, 3 semillas del fine-tuning.
4. Mask R-CNN Swin-T con mmdet: 3 semillas, max_per_img ≥ 800, anclas pequeñas.
5. Hover-Net ligero propio en PyTorch: 3 semillas.
6. SAM ViT-B: zero-shot automático y con prompts de caja (cajas GT y cajas del mejor detector). Solo inferencia, sin fine-tuning.
7. Ablaciones (solo U-Net++, un factor a la vez, 3 semillas): sin clase borde, sin augmentación, pérdida BCE vs Dice+BCE, sin h-maxima.
8. Si sobra tiempo:
   - leave-one-cell-type-out con U-Net++
   - robustez a perturbaciones (blur, ruido, contraste) en test
   - incertidumbre (TTA o MC-dropout)
   - Grad-CAM
   - eficiencia (params, FLOPs, latencia, VRAM)

Presupuesto: estima el tiempo de cada corrida con una prueba corta antes de las 23:59 y ajusta épocas para que todo (1–7) quepa en ~16 h. Si no cabe, recorta de abajo hacia arriba y anótalo como desviación del preregistro.

## Salidas obligatorias (formato común para todos los modelos)
- `proyecto\outputs\seg\<modelo>\s<semilla>\pred_test\<image_id>.npz`: mapa de etiquetas de instancias (uint16).
  - Más una probabilidad o score por instancia si el modelo lo da.
- `proyecto\outputs\seg\<modelo>\s<semilla>\metrics_test.csv`: una fila por imagen, salida de `evaluate_image`, más la columna `cell_type`.
- `proyecto\outputs\seg\<modelo>\s<semilla>\run.json`:
  - hiperparámetros y semilla
  - tiempo de entrenamiento e inferencia
  - pico de VRAM
  - número de parámetros
  - versiones de librerías
  - curvas de pérdida
- `proyecto\outputs\seg\resumen.csv`: modelo × semilla × métricas medias, más un IC bootstrap.

Cuando termines la cola, haz un zip de `proyecto\outputs\seg\`. Ivan lo pasa al otro hilo, que escribe la evaluación estadística y el Jupyter Book.

## Antes de las 23:59 debes dejar hecho
1. Entornos instalados y verificados: `torch.cuda.is_available()`, más los imports de cellpose, segment_anything y mmdet.
2. Pesos descargados: SAM ViT-B, cyto2 y Swin-T con pesos de ImageNet/COCO.
3. Cada script probado con 2 imágenes y 1 época.
4. `cola_seg.ps1` lista, con la tabla de tiempos estimados.
5. Un mensaje para mí con el comando exacto que corro a las 23:59.
