# Comandos de reproducción (desde proyecto/). Requiere TAREA3_DATA apuntando a los datos y KERAS_BACKEND=torch.
PY ?= python
export KERAS_BACKEND = torch

.PHONY: test lint seg nlp analisis deriva modelos serve book reproduce

test:            ## pruebas unitarias, de datos y de la API
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src app tests scripts seg

seg:             ## cola completa de segmentación (≈ 18 h en una RTX 3060); reanuda lo ya hecho
	powershell -ExecutionPolicy Bypass -File seg/cola_seg.ps1

nlp:             ## modelos ligeros de NLP (DistilBERT: ver ../distilbert/LEEME.md)
	$(PY) scripts/nlp_ligeros.py --modelos base lr nbsvm fasttext xgb cnn bilstm --trials 10 --sin-anidada

analisis:        ## tablas, pruebas estadísticas, calibración y figuras a partir de las predicciones guardadas
	cd seg && $(PY) estadistica.py && $(PY) calibracion.py
	$(PY) scripts/nlp_analisis.py

deriva:          ## experimento de deriva simulada (RQ8)
	$(PY) scripts/deriva.py

modelos:         ## exporta los artefactos que sirve la API a models/
	$(PY) scripts/exportar_modelos.py

serve:
	uvicorn app.main:app --port 8000

book:
	jupyter-book build .

reproduce: analisis deriva modelos test   ## regenera todas las tablas y figuras sin reentrenar
