# Tarea 3 – Deep Learning (sección 4.8)

Tarea 3 del curso de Deep Learning, Maestría – Universidad del Norte (Uninorte).
Dos partes: segmentación de instancias celulares (imágenes) y clasificación de texto con DistilBERT (NLP).

## Estructura

```
.
├── proyecto/                  # Código principal
│   ├── src/tarea3/            # Paquete: datos, splits, métricas, calibración, estadística
│   ├── tests/                 # Pruebas (pytest)
│   ├── book/                  # Documentación y preregistro
│   ├── outputs/seg_splits.csv # Particiones fijas para segmentación
│   └── pyproject.toml
├── companero_distilbert/      # Script autónomo de DistilBERT (parte NLP)
│   ├── distilbert_jarvis.py
│   ├── nlp_dedup.parquet      # Datos de texto ya deduplicados
│   └── LEEME.md               # Instrucciones de ejecución
└── PROMPT_CLAUDE_CODE_SEG.md  # Especificación de la parte de segmentación
```

Los datos crudos (`jarvis/`, `sartorious/`), las salidas (`salidas/`) y los pesos de los modelos no se versionan.

## Para mi compañero

Corre la carpeta [`companero_distilbert/`](companero_distilbert/) siguiendo su [`LEEME.md`](companero_distilbert/LEEME.md). Necesitas una GPU NVIDIA; al terminar, comprime la carpeta `salidas` y envíamela.
