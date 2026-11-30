# Datasheet: Jarvis Calling Hiring Contest (hojas de vida)

Formato adaptado de Gebru et al. (2021).

**Motivación.** Es un conjunto de hojas de vida etiquetadas por categoría profesional, publicado como reto de clasificación de texto en un contexto de reclutamiento.

**Composición.**
- 2 484 documentos en inglés, con las columnas `ID`, `Resume_str` (texto), `Resume_html` y `Category`. Hay 24 categorías, con razón de desbalance máx/mín de 5.45.
- La longitud mediana es de 757 palabras (p95 = 1 399).
- Tras deduplicar quedan 2 478 documentos: se quitaron 4 duplicados exactos, 5 pares casi duplicados (MinHash, Jaccard ≥ 0.8; ninguno con etiqueta distinta) y 1 documento vacío.

**Recolección y anotación.** Según la fuente, las hojas de vida provienen de un portal de empleo. La etiqueta corresponde a la categoría de la oferta o del portal, no a una anotación experta independiente.

**Anonimización.** Los nombres de empresa, ciudad y estado están reemplazados por placeholders (100 % de los documentos). Persisten algunos correos (0.8 %), teléfonos (2.5 %) y URL (4.0 %).

**Atributos protegidos y proxies.** Hay pronombres de género (2.5 % femeninos, 4.3 % masculinos), menciones de nacionalidad o visa (3.6 %) y de edad (0.4 %). No hay atributos protegidos etiquetados, de modo que la equidad solo puede auditarse con pruebas contrafactuales y proxies.

**Preprocesamiento aplicado en este trabajo.**
- Deduplicación previa a la partición.
- Partición 70/15/15 estratificada por categoría (`outputs/nlp_splits.csv`).
- Para los modelos ligeros: limpieza estándar (minúsculas, sin símbolos ni *stopwords*). Para DistilBERT: texto mínimo con truncamiento cabeza + cola.
- Vocabulario, TF-IDF y Word2Vec ajustados solo con train (o train + val en el modelo final).

**Limitaciones y sesgos.**
- En el 67 % de los documentos, el título del cargo (primeras palabras) nombra la categoría: es un atajo léxico. Si al clasificador TF-IDF + LR se le da solo esas 8 palabras, obtiene un F1 macro mayor que con el documento completo (0.641 frente a 0.619).
- El *confident learning* estima un 13.2 % de etiquetas dudosas, concentradas en categorías solapadas.
- Hay un solo idioma y un solo portal.

**Usos previstos.** Docencia e investigación en clasificación de texto y auditoría de atajos.

**Usos no previstos.** **Tomar decisiones automáticas sobre candidatos reales.** Ver la discusión de equidad y riesgo.

**Privacidad.** El conjunto es público y viene anonimizado. El repositorio incluye la versión deduplicada (`nlp_dedup.parquet`) para que el análisis sea reproducible. Quedan restos de PII (correos y teléfonos en < 3 % de los documentos), que deberían eliminarse antes de cualquier uso fuera de la docencia.
