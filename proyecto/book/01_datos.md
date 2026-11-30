# Datos y auditoría

El análisis completo, con código, figuras y salidas, está en los notebooks `01_seg_eda_audit` y `04_nlp_eda_audit` (capítulos siguientes). Este capítulo resume las cifras que condicionan el diseño. Las fichas formales de cada conjunto están en los *datasheets*.

## Sartorius: segmentación de instancias celulares

- **Datos y particiones:**
  - 606 imágenes de contraste de fase de 520 × 704 px en escala de grises de 8 bits, con 73 585 instancias anotadas en RLE. Tipos celulares: cort (53 % de las imágenes), shsy5y (26 %) y astro (22 %).
  - Partición 70/15/15 agrupada por `sample_id` y estratificada por tipo: 432/87/87.
  - Ningún par de imágenes casi idénticas cruza particiones (dHash, Hamming ≤ 5).
- **Desbalance de conteos:**
  - shsy5y aporta el 71 % de las instancias, con 337 células por imagen [IC 95 % 314, 361], frente a 80 en astro y 34 en cort.
  - CV del conteo = 1.25 y Gini = 0.58.
  - Por eso las métricas se calculan por imagen y se estratifican por tipo.
- **Tamaño:** la mediana del área es 215 px; astro es ~4× mayor (665 px) y el área sigue una lognormal. El 47 % de las instancias tiene un lado menor de 16 px. Esto justifica la resolución nativa sin reescalar y los *anchors* pequeños de Mask R-CNN.
- **Densidad y contacto:** el 80 % (shsy5y) y el 91 % (astro) de las células tocan a otra. El riesgo dominante es la fusión, lo que justifica la clase borde y los marcadores por h-maxima.
- **Calidad:**
  - El 5.1 % de las imágenes está desenfocado; no hay saturación ni gradientes de iluminación fuertes.
  - Hay efecto de lote: la fecha de muestra es distinguible con AUC de 0.61 a 0.78.
  - El ICC de la intensidad por `sample_id` es 0.61, lo que motiva el modelo mixto por placa.
- **Anotación:** no hay instancias < 30 px ni máscaras fragmentadas, y el solape es mínimo. La revisión manual se limitó a 20 imágenes (un revisor).

## Jarvis: clasificación de hojas de vida (24 categorías)

- **Deduplicación y partición:**
  - 2 484 documentos; tras quitar 4 duplicados exactos, 5 casi duplicados (MinHash, Jaccard ≥ 0.8) y 1 vacío, quedan 2 478.
  - Partición 70/15/15 estratificada: 1 734/372/372.
  - OOV en test: 1.5 % de los tokens.
- **Clases:** razón de desbalance máx/mín = 5.45, lo que justifica el F1 macro como métrica primaria.
- **Longitud:** la mediana es de 757 palabras (p95 = 1 399), y el 90 % de los documentos excede 512 tokens WordPiece. Esto justifica el truncamiento cabeza + cola en DistilBERT. También hace que el BiLSTM y la CNN (secuencias de 50 o 100 tokens) solo vean el inicio del documento.
- **Ruido de etiquetas:** el *confident learning* marca el 13.2 % del train, concentrado en categorías afines (ADVOCATE↔HEALTHCARE, CONSULTANT↔IT).
- **Atajo léxico:**
  - En el 67.3 % de los documentos, las primeras 8 palabras contienen el nombre de la categoría. El cargo encabeza la hoja de vida.
  - Por categoría va del 6 % (AUTOMOBILE, AGRICULTURE) al 100 % (HR).
  - El filtro original `len > 2` excluía «hr» y reportaba 0 % para HR; se corrigió.
  - En el capítulo de robustez se mide cuánto del rendimiento explica este atajo.
- **PII y proxies protegidos:**
  - El texto viene anonimizado con placeholders («Company Name», «City», «State») en el 100 % de los documentos.
  - Persisten pronombres (2.5 % femeninos, 4.3 % masculinos), menciones de nacionalidad o visa (3.6 %) y de edad (0.4 %).
