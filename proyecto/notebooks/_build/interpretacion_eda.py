"""Completa las secciones de interpretación cuantitativa de los notebooks 01 y 04 (cifras tomadas de sus salidas)."""
import json

S01 = """## 6. Interpretación cuantitativa e implicaciones de diseño

**¿Imágenes homogéneas?** La intensidad media es ≈128 en todas las imágenes (vienen normalizadas por el adquisidor), así que el CV entre placas de la media (0.000) no es informativo. Lo que sí varía es el contraste: la DE de intensidad es 8.2 en astro frente a 13.7–15.1 en shsy5y y cort, y el ICC de la intensidad por `sample_id` es 0.61. Hay efecto de lote: un clasificador distingue la fecha de muestra con AUC de 0.61 a 0.78 (p de permutación = 0.048 en los tres tipos).

**¿Desbalance?** El conteo por imagen tiene CV = 1.25 y Gini = 0.58. shsy5y aporta el 25.6 % de las imágenes pero el 71.1 % de las instancias: 337 células por imagen [IC 95 % 314, 361], frente a 80 en astro y 34 en cort. Un promedio por instancia lo dominaría shsy5y; por eso la métrica se calcula por imagen y se estratifica por tipo celular.

**¿Células pequeñas o grandes?** La mediana del área es 215 px (p5 = 83, p95 = 907). astro es ~4× mayor (mediana 665 px) y con cola pesada; el área sigue una lognormal (KS p = 0.14–0.70, la gamma se rechaza). El 47 % de las instancias tiene el lado de su caja menor que 16 px y el 90 % menor que 32 px.

**¿Ruido o artefactos?** El 5.1 % de las imágenes está desenfocado (var. del Laplaciano < p5). No hay gradiente fuerte de iluminación ni saturación. El solape entre máscaras es mínimo (mediana 0.4 % en astro). No hay instancias < 30 px, máscaras fragmentadas ni imágenes casi idénticas entre placas (dHash, Hamming ≤ 5: 0 pares).

**Implicaciones de diseño (aplicadas en los modelos):**
1. Resolución nativa con *padding*, sin reescalar: reducir a ×0.5 deja el 2 % de las instancias por debajo de 16 px.
2. Mask R-CNN con *anchors* pequeños (escala 4, es decir 16 px en P2), imagen ×1.5 y `max_per_img` = 1000, porque shsy5y llega a 790 células por imagen.
3. Clase «borde/contacto» en U-Net++ y marcadores por h-maxima: el 80–91 % de las células de shsy5y y astro tocan a otra, así que el riesgo de fusión domina.
4. Partición agrupada por `sample_id` y estratificada por tipo (432/87/87), y métricas por imagen y por tipo celular, por el efecto de lote y el desbalance de conteos.
5. *Augmentation* fotométrica (contraste y brillo) por la variabilidad de contraste entre tipos; el desenfoque (5 % de las imágenes) motiva la prueba de robustez con *blur*.
6. Cellpose estima el diámetro por imagen en vez de fijarlo, porque astro tiene un tamaño distinto a los otros dos tipos.

**Limitación:** la cota de ruido de anotación se basa en la inspección visual de 20 imágenes, no en una re-anotación.
"""

S04 = """## 4. Interpretación cuantitativa e implicaciones de diseño

**¿Clases balanceadas?** No del todo: hay 24 categorías con razón máx/mín de 5.45. Por eso la métrica primaria es el F1 macro y se reporta además la matriz de confusión normalizada por clase.

**¿Textos cortos o largos?** Largos: la mediana es de 757 palabras, el p95 de 1 399 y el p99 de 2 053. Se estiman unos 984 tokens WordPiece de mediana, y el 90 % de los documentos excede 512 tokens. De ahí sale la estrategia cabeza + cola (128 + 382 tokens) de DistilBERT, y por lo mismo las longitudes de la rejilla del BiLSTM (50 y 100) solo ven el inicio del documento. Esto se declara: el inicio contiene el título del cargo (ver atajo).

**¿Ruido?**
- 4 documentos en duplicados exactos y 5 pares casi duplicados (MinHash, Jaccard ≥ 0.8), ninguno con etiqueta distinta. Tras deduplicar quedan 2 478 documentos.
- OOV de test = 1.5 % de los tokens.
- El *confident learning* marca el 13.2 % del train como sospechoso, sobre todo en pares de categorías afines (ADVOCATE↔HEALTHCARE, CONSULTANT↔IT, ENGINEERING↔IT). Eso indica categorías solapadas más que errores de anotación puros.

**Riesgos de atajo:**
- En el 67.3 % de los documentos, las primeras 8 palabras contienen el nombre de la categoría (HR: 100 %; TEACHER, DESIGNER y CONSULTANT: ≥ 97 %; AUTOMOBILE y AGRICULTURE: 6 %). Antes de la corrección del filtro `len > 2`, la palabra «hr» quedaba excluida y HR salía en 0 %.
- El placeholder «Company Name / City / State» aparece en el 100 % de los documentos. No discrimina entre clases, pero domina las frecuencias.
- Hay proxies de atributos protegidos: pronombres (2.5 % femeninos, 4.3 % masculinos), nacionalidad o visa (3.6 %) y edad (0.4 %).

**Plan de verificación:** ablación que enmascara las primeras 8 palabras (título) y mide la caída de F1, y pruebas contrafactuales de pronombres y nombres sobre los modelos ligeros (capítulo de robustez y equidad).

**Limitación:** la tasa de error de etiqueta es la estimación automática del *confident learning*; no hubo revisión manual con dos anotadores.
"""

p = "notebooks/01_seg_eda_audit.ipynb"; j = json.load(open(p, encoding="utf-8"))
if "Implicaciones" in "".join(j["cells"][-1]["source"]):
    j["cells"][-1]["source"] = S01
json.dump(j, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

p = "notebooks/04_nlp_eda_audit.ipynb"; j = json.load(open(p, encoding="utf-8"))
if not "".join(j["cells"][-1]["source"]).startswith("## 4. Interpretación"):
    j["cells"].append({"cell_type": "markdown", "metadata": {}, "source": S04})
json.dump(j, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok")
