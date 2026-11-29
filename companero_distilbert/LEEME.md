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
