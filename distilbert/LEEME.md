# DistilBERT, Tarea 3 (parte NLP)

Necesitas una GPU NVIDIA y Python 3.10–3.12. Tiempo estimado en una 3050: unas 3–5 h. Es un cálculo inferido de ~47 épocas a ~4–6 min cada una, no está medido. Si se corta, vuelve a correr el mismo comando y sigue donde iba.

1. Instala (en un entorno nuevo):
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   pip install transformers pandas pyarrow scikit-learn
2. Prueba de 2 minutos (descarga un modelo pequeño y verifica todo):
   python distilbert_jarvis.py --prueba
3. Corrida completa:
   python distilbert_jarvis.py
   Si sale "CUDA out of memory": python distilbert_jarvis.py --bs 4 --accum 4
4. Al final, comprime la carpeta `salidas` y mándasela a Ivan.

No cierres la terminal ni suspendas el PC mientras corre.

## Nota de entorno (corrida del 29/11/2026)

Con las instrucciones del paso 1 tal cual, la prueba falla:
- `pip install transformers` hoy instala la 5.x, que no puede crear el tokenizer de `prajjwal1/bert-tiny` (pide sentencepiece/tiktoken).
- Con `transformers<5`, cargar pesos `.bin` exige torch >= 2.6 (CVE-2025-32434), y el índice `cu121` solo llega a torch 2.5.1.

Instalación que sí funcionó (Python 3.11, driver con CUDA 13.1):

    pip install torch --index-url https://download.pytorch.org/whl/cu126
    pip install "transformers<5" pandas pyarrow scikit-learn

Versiones: torch 2.14.1+cu126, transformers 4.57.6.

## Resultado de la corrida completa

- GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU, pico de VRAM ~2.1 GB, `--bs 8 --accum 2` (no hizo falta `--bs 4 --accum 4`), sin reanudaciones.
- Tiempo total: ~36 min (~45 s por época).
- Mejor HPO: lr=3e-5, 6 épocas (F1_val = 0.7606).
- F1 macro test por semilla: 0.8006, 0.7889, 0.7977, 0.7873, 0.7947 → **0.7938 ± 0.0051** (desv. poblacional; 0.0056 con ddof=1).
- Salidas en `salidas/` (incluye también los archivos `_prueba` de la prueba corta).
