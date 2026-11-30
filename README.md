# Tarea 3: Deep Learning (sección 4.8)

Tarea 3 del curso de Deep Learning de la Maestría (Universidad del Norte). Compara modelos clásicos y de *deep learning* en dos dominios, con protocolo pre-registrado e inferencia estadística:
- **Segmentación de instancias celulares** (Sartorius): Otsu, Mask R-CNN Swin-T, Hover-Net, U-Net++ propio en Keras, Cellpose y SAM.
- **Clasificación de hojas de vida** (Jarvis): baselines, NB-SVM, XGBoost, FastText, CNN-1D, BiLSTM y DistilBERT.

El informe es un Jupyter Book: `proyecto/_toc.yml` y `proyecto/book/`.

## Estructura

```
.
├── .github/workflows/ci.yml   # lint + pruebas + build de la imagen + prueba de humo
├── distilbert/                # script autónomo de DistilBERT y sus salidas (5 semillas)
└── proyecto/
    ├── _config.yml, _toc.yml  # Jupyter Book
    ├── book/                  # capítulos (pre-registro, métodos, resultados, discusión...) y figuras
    ├── notebooks/             # EDA y auditoría (01, 04), teoría 4.8.23 y ejercicios, ya ejecutados
    ├── src/tarea3/            # paquete: RLE, métricas, estadística, calibración, particiones, texto
    ├── tests/                 # pytest: utilidades y API
    ├── seg/                   # scripts de segmentación (un script por modelo), cola, estadística y calibración
    ├── scripts/               # NLP ligeros, análisis de NLP, deriva, exportación de modelos
    ├── app/                   # API FastAPI
    ├── models/                # artefactos servidos (Cellpose fine-tuned, NB-SVM)
    ├── reports/               # model cards y datasheets
    ├── outputs/               # particiones, predicciones y métricas por imagen/documento, tablas estadísticas
    ├── Dockerfile, requirements-api.lock, requirements-ci.txt, Makefile, pyproject.toml
```

## Instalación

Usar Python 3.11 con PyTorch 2.6 (CUDA 12.4 para entrenar) y además:

```
pip install keras==3.15.1 cellpose==3.1.1.2 segment-anything optuna scikit-image scikit-learn xgboost gensim fasttext-wheel statsmodels datasketch fastapi uvicorn httpx python-multipart pytest ruff
pip install -e proyecto
```

- **Mask R-CNN** usa un entorno aparte, con MMDetection 3.3, mmcv 2.1 y torch 2.1.2 + cu121.
- **DistilBERT:** ver `distilbert/LEEME.md`.
- **Variables de entorno:** `TAREA3_DATA=<ruta a los datos de Sartorius>` y `KERAS_BACKEND=torch`.

## Reproducción (desde `proyecto/`)

| Comando | Qué hace |
|---|---|
| `make test` | Pruebas unitarias y de la API (19) |
| `make reproduce` | Regenera desde las predicciones guardadas, sin reentrenar, las tablas, las pruebas estadísticas, la calibración, la deriva y los modelos servidos |
| `make seg` | Reentrena todo segmentación con la cola reanudable (≈ 18 h en una RTX 3060) |
| `make nlp` | Reentrena los modelos ligeros de NLP (≈ 1.5 h) |
| `make serve` | Levanta la API en `localhost:8000` |
| `docker build -t tarea3-api proyecto` | Construye la imagen de inferencia |
| `make book` | Compila el Jupyter Book (requiere `jupyter-book`) |

## Datos

- **No se versionan:** las imágenes de Sartorius y los pesos de entrenamiento (`salidas/`). Sí se versionan las particiones, las predicciones y las métricas.
- **Texto de Jarvis:** el conjunto público ya deduplicado (`nlp_dedup.parquet`) está incluido para que el análisis sea reproducible.
