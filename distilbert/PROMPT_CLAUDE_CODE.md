# Prompt para Claude Code: DistilBERT (Tarea 3)

Abre Claude Code en la carpeta donde clonaste este repo y pega todo lo de abajo.

---

Vas a ejecutar la parte de clasificación de texto con DistilBERT de la Tarea 3 de Deep Learning (sección 4.8, Uninorte). El script ya está escrito y probado. Tu trabajo es preparar el entorno, verificar que corre y dejar terminada la corrida completa en la GPU de este PC.

## Contexto
- La tarea es clasificar hojas de vida del dataset Jarvis en 24 categorías. La métrica principal es F1 macro.
- Todo lo necesario está en la carpeta `distilbert/`:
  - `distilbert_jarvis.py`: el script de entrenamiento y evaluación.
  - `nlp_dedup.parquet`: los datos ya deduplicados y con el split fijo en la columna `split` (train/val/test). Las otras columnas que usa el script son `text`, `Category` e `ID`.
  - `LEEME.md`: instrucciones resumidas.
- El diseño está preregistrado:
  - Modelo `distilbert-base-uncased`.
  - Truncamiento head+tail: los primeros 128 tokens y los últimos 382.
  - HPO de 4 trials sobre val.
  - Luego 5 semillas con la mejor configuración.
  - Early stopping por F1 macro en val.
  - Temperature scaling en val.
- El resto del repo (`proyecto/`) es la parte de segmentación. No lo necesitas; ignóralo.

## Reglas
- **No modifiques `distilbert_jarvis.py`**: ni hiperparámetros, ni trials, ni semillas, ni truncamiento. Las únicas opciones permitidas son las de línea de comandos (`--prueba`, `--bs`, `--accum`).
- No modifiques `nlp_dedup.parquet`.
- No hagas commits ni push al repo.
- Si algo falla y la solución requiere cambiar el script, detente y explícame el error en vez de cambiarlo.

## Pasos
1. **Revisa el hardware.** Corre `nvidia-smi` y anota la GPU, la VRAM y la versión de CUDA del driver. Se necesita una GPU NVIDIA. Si no hay, detente y avísame.
2. **Crea un entorno nuevo** con Python 3.10, 3.11 o 3.12 (venv o conda, el que haya disponible).
   - Instala PyTorch con CUDA, eligiendo la versión de wheel compatible con el driver. Por defecto: `pip install torch --index-url https://download.pytorch.org/whl/cu121`.
   - Instala `pip install transformers pandas pyarrow scikit-learn`.
   - Verifica que `torch.cuda.is_available()` devuelve `True`.
3. **Haz la prueba corta.** Desde `distilbert/`, corre `python distilbert_jarvis.py --prueba`. Tarda unos 2 minutos, usa un modelo pequeño y deja archivos con sufijo `_prueba` en `salidas/`. Confirma que terminó con la línea `FIN.`.
4. **Lanza la corrida completa:** `python distilbert_jarvis.py`.
   - Si sale `CUDA out of memory`, usa `python distilbert_jarvis.py --bs 4 --accum 4`. El lote efectivo sigue siendo 16.
   - El script reanuda solo: si se corta, vuelve a correr el mismo comando y sigue donde iba.
   - Son ~32–47 épocas en total; en una GPU tipo RTX 3050 se estiman 3–5 h. El PC no debe apagarse ni suspenderse mientras corre.
5. **Supervisa.** Revisa `salidas/log.txt` de vez en cuando. Si el proceso muere, reanúdalo con el mismo comando.

## Entregable
Cuando el log muestre `FIN. F1 macro test = ...`:
1. Verifica que en `salidas/` estén:
   - `distilbert_pred_test.parquet`
   - `distilbert_pred_val_s0.parquet` … `_s4.parquet`
   - `distilbert_seed0.json` … `distilbert_seed4.json`
   - `hpo.json`
   - `distilbert_resumen.json`
   - `log.txt`
2. Comprime la carpeta `salidas/` en `salidas_distilbert.zip`.
3. Dame un resumen corto:
   - GPU usada
   - mejor configuración del HPO
   - F1 macro de test por semilla, con media ± desviación
   - tiempo total
   - si hubo que usar `--bs 4 --accum 4` o reanudar
