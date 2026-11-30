# Model card: NB-SVM para categoría profesional (servicio `/predict_text`)

Formato adaptado de Mitchell et al. (2019). El nombre del archivo se conserva por compatibilidad del índice; el modelo servido es NB-SVM.

**Detalles.**
- NB-SVM (Wang y Manning, 2012): TF-IDF binario de unigramas y bigramas (min_df = 4, 20 000 rasgos) escalado por la razón logarítmica de Naive Bayes, con una regresión logística uno-contra-resto por clase (C = 0.71).
- Hiperparámetros elegidos con Optuna (10 trials) en validación.
- Reentrenado con train + val (2 106 documentos) y semilla 0 (el modelo es determinista).
- Código en `src/tarea3/modelos_texto.py`; artefacto `models/texto.joblib`, versión `nbsvm-1.0`.

**Uso previsto.** Clasificar una hoja de vida en inglés en una de 24 categorías profesionales para **apoyar** el enrutamiento hacia un reclutador humano.

**Uso no previsto.** Decidir automáticamente sobre la contratación, el filtrado o el ranking de candidatos; otros idiomas; textos que no sean hojas de vida.

**Métricas (test, 372 documentos).**
- F1 macro = 0.774 [0.712, 0.817], accuracy = 0.809, MCC = 0.801, ROC-AUC macro = 0.969.
- ECE = 0.095: está moderadamente descalibrado, y su probabilidad no debe leerse como certeza.
- Frente a DistilBERT (0.794): ΔF1 = −0.020, por debajo del efecto mínimo relevante pre-registrado (δ = 0.03).

**Robustez.**
- Quitar las primeras 8 palabras (el título del cargo) reduce el F1 solo a 0.748: el modelo usa el contenido, no solo el atajo del título.
- Ante un 20 % de palabras fuera del vocabulario, el F1 baja a 0.738; el monitor de deriva lo detecta con poder del 100 %.

**Equidad.**
- Intercambiar pronombres (he ↔ she, etc.) en los 16 documentos de test que los contienen no cambió ninguna predicción (Δp máx. medio = 0.0004).
- El poder de la prueba es bajo y no hay atributos protegidos etiquetados para auditar métricas por subgrupo.

**Riesgos y mitigación.**
- Hay categorías solapadas (ADVOCATE↔HEALTHCARE, CONSULTANT↔IT) y un 13 % de etiquetas dudosas.
- Mitigación: revisión humana obligatoria; derivar a revisión las predicciones de baja confianza; explicación por los n-gramas de mayor peso; monitoreo de deriva y reentrenamiento solo si la métrica con etiquetas tardías cae más de δ.

**Costo.** ~8 s de entrenamiento en CPU. Latencia de inferencia en CPU, incluida la limpieza: p50 = 12.8 ms y p95 = 21.1 ms por documento (50 documentos). Artefacto de 8.4 MB.
