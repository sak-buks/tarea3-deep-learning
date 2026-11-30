#!/bin/bash
# Bloque 3: modelos ligeros de NLP, uno por proceso para aislar fallos.
cd "$(dirname "$0")/.."
export KERAS_BACKEND=torch PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
export TAREA3_DATA="$(cd .. && pwd)/sartorious/data"
PY=/c/Users/ivanj/miniconda3/envs/t3_seg/python.exe
for m in nbsvm fasttext xgb cnn bilstm; do
  echo "=== $m $(date +%H:%M)"
  $PY scripts/nlp_ligeros.py --modelos $m --trials 10 --sin-anidada > logs/nlp_$m.log 2>&1 && echo "OK $m $(date +%H:%M)" || echo "FALLO $m $(date +%H:%M)"
done
