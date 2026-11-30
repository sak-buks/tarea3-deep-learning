# Datasheet: Sartorius Cell Instance Segmentation

Formato adaptado de Gebru et al. (2021).

**Motivación.** El conjunto se publicó en la competencia de Kaggle «Sartorius – Cell Instance Segmentation» (2021) para segmentar neuronas individuales en microscopía de contraste de fase, un problema difícil por el bajo contraste y la morfología irregular de las células.

**Composición.**
- 606 imágenes anotadas de 520 × 704 px, en escala de grises de 8 bits (verificado: un canal). Archivo PNG por imagen y `train.csv` con una fila por instancia, en RLE de 1 índice y orden de filas.
- 73 585 instancias, en tres tipos celulares:

  | Tipo | Imágenes | Instancias | Células por imagen (media) | Área mediana |
  |---|---|---|---|---|
  | cort | 320 | 10 777 | 34 | 208 px |
  | shsy5y | 155 | 52 286 | 337 | 193 px |
  | astro | 131 | 10 522 | 80 | 665 px |

- Metadatos: `sample_id` (placa, pozo y vessel), `plate_time`, `sample_date` y `elapsed_timedelta`.
- Hay imágenes adicionales sin anotar (`train_semi_supervised`, LIVECell) que no se usaron.

**Discrepancias con el enunciado.** Las imágenes son de un canal, no RGB. Hay solapes mínimos entre máscaras: mediana del 0.4 % de los píxeles en astro. Según la documentación de la competencia, las anotaciones de astro son menos completas; no se verificó con una re-anotación.

**Recolección y anotación.** Las imágenes vienen de un microscopio de contraste de fase de un único fabricante (Sartorius, IncuCyte) y las anotaciones son manuales. No se dispone del protocolo de anotación ni del acuerdo entre anotadores.

**Preprocesamiento aplicado en este trabajo.**
- Decodificación RLE a mapa de etiquetas; cuando hay solape, prevalece la primera instancia.
- Partición 70/15/15 agrupada por `sample_id` y estratificada por tipo celular (`outputs/seg_splits.csv`).
- Normalización por imagen dentro de cada modelo.

**Usos previstos.** Investigación y docencia en segmentación de instancias celulares; comparación de métodos sobre microscopía de contraste de fase de este instrumento.

**Usos no previstos.** Diagnóstico clínico; otros microscopios, modalidades (fluorescencia, campo claro) o tipos celulares sin re-validación. El experimento LOCO muestra caídas severas de AP ante un tipo celular no visto: 0.022 en astro y 0.033 en shsy5y.

**Limitaciones y sesgos.**
- Hay efecto de lote por fecha de muestra (AUC 0.61–0.78).
- Las imágenes están muy desbalanceadas en conteo de instancias.
- No hay repeticiones de anotación.

**Privacidad.** No contiene datos personales.

**Licencia.** Términos de la competencia de Kaggle, de uso no comercial e investigación. Los datos no se redistribuyen en el repositorio.
