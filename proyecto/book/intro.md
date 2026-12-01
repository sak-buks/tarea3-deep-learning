# Resumen

**Autores:** Iván Berrío y Jaime Besada. Tarea 3, Deep Learning (Maestría, Universidad del Norte), 2026.

Este trabajo compara, con un protocolo pre-registrado e inferencia estadística, modelos clásicos y de *deep learning* en dos dominios:
- **Segmentación de instancias celulares** en microscopía de contraste de fase (Sartorius [Sartorius, 2021]: 606 imágenes, 73 585 células, 3 tipos celulares).
- **Clasificación de hojas de vida** en 24 categorías profesionales (Jarvis [Bhawal, 2021]: 2 478 documentos tras deduplicar).

**Segmentación.**
- Se evaluaron 6 paradigmas: Otsu + watershed, Mask R-CNN [He et al., 2017] con *backbone* Swin-T [Liu et al., 2021], Hover-Net [Graham et al., 2019], U-Net++ [Zhou et al., 2018] propio en Keras, Cellpose [Stringer et al., 2021; Pachitariu y Stringer, 2022] (zero-shot y fine-tuned) y SAM [Kirillov et al., 2023] en tres modalidades. Los entrenables, con 3 semillas cada uno.
- **El mejor es Cellpose fine-tuned**, con AP@[.5:.95] = 0.283 [IC 95 % 0.250, 0.319]. Es significativamente mejor que todos los demás tras la corrección de Holm, y supera en más del efecto mínimo relevante (δ = 0.03) a Mask R-CNN (0.243). Mask R-CNN, Hover-Net y U-Net++ son prácticamente equivalentes entre sí.
- **Las métricas de píxel saturan:** el AUC es > 0.97 y no discrimina entre modelos (H2 confirmada).
- **El ranking cambia por tipo celular** (H3 confirmada), y ningún modelo resuelve astro (AP ≤ 0.11).
- **Ablaciones de U-Net++:** h-maxima y la clase borde aportan ~0.02 de AP cada una. Quitar la aumentación *mejora* ligeramente el resultado.
- **Robustez:** todos los modelos colapsan ante un desenfoque de σ ≥ 1.5 px y ante tipos celulares no vistos (LOCO).

**NLP.**
- DistilBERT [Sanh et al., 2019] es el mejor modelo: F1 macro = 0.794 ± 0.006 en 5 semillas.
- Un NB-SVM [Wang y Manning, 2012] queda a 0.020, por debajo de δ y con una fracción del costo.
- **H4 se refuta:** DistilBERT supera a TF-IDF + XGBoost [Chen y Guestrin, 2016] por 0.10.
- **H5 se refuta:** DistilBERT está *sub*confiado, no sobreconfiado.
- **Atajo léxico:** el título del cargo encabeza la hoja de vida, y un clasificador lineal obtiene más F1 con solo las primeras 8 palabras que con el documento completo.
- No recomendamos el uso automático del modelo para decisiones sobre personas.

**Despliegue.**
- **API** en FastAPI con los mejores modelos que corren en CPU (Cellpose fine-tuned y NB-SVM), Dockerfile y CI.
- **Experimento de deriva simulada:** el detector alerta antes de que la métrica caiga de forma relevante, con una tasa de falsas alarmas del 3.5–9 %.

## Cómo leer este libro

| Capítulo | Contenido |
|---|---|
| Pre-registro y Métodos | Protocolo congelado y las 13 desviaciones declaradas |
| Datos y auditoría | Resumen y notebooks ejecutados del EDA y de la auditoría de fugas, duplicados, ruido y atajos |
| Resultados | Segmentación, NLP y robustez, calibración y equidad. Toda cifra lleva su IC y sale de archivos en `outputs/` |
| Despliegue y gobernanza | API, Docker, CI, experimento de deriva, *model cards* y *datasheets* |
| Discusión | Veredicto por hipótesis, decisión multicriterio, amenazas a la validez, autoevaluación tipo revisión por pares y declaración de uso de IA |
| Anexos | Fundamentos teóricos (sección 4.8.23) con verificación numérica, y valores de referencia de los ejercicios a mano |

**Reproducción:** `make reproduce` regenera desde las predicciones guardadas todas las tablas y figuras, sin reentrenar. Ver `README.md`.
