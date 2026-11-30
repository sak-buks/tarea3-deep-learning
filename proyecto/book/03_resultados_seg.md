# Resultados: segmentación de instancias

Todas las cifras son de **test**: 87 imágenes, evaluado una sola vez por modelo final. Se reporta la media por imagen con su [IC 95 % bootstrap]. En los modelos con 3 semillas, la métrica de cada imagen es el promedio de las semillas. Fuentes: `outputs/seg/estadistica/` (generado por `seg/estadistica.py`) y `outputs/seg/resumen.csv`.

## Tabla principal

| Modelo | Semillas | AP@[.5:.95] | PQ | Dice | AUC-ROC píxel | Balanced acc. píxel | Inferencia (s/img) |
|---|---|---|---|---|---|---|---|
| Cellpose cyto2 fine-tuned | 3 | **0.283 [0.250, 0.319]** | 0.518 [0.481, 0.557] | 0.716 | 0.983 | 0.833 | 0.77 |
| Mask R-CNN Swin-T | 3 | 0.243 [0.214, 0.274] | 0.474 [0.439, 0.510] | 0.679 | n/a | 0.804 | 0.26* |
| Hover-Net | 3 | 0.230 [0.198, 0.264] | 0.442 [0.400, 0.486] | 0.783 | 0.982 | 0.896 | 0.17 |
| U-Net++ + watershed | 3 | 0.218 [0.187, 0.253] | 0.439 [0.400, 0.480] | 0.745 | 0.979 | 0.865 | 0.30 |
| SAM ViT-B (cajas de Mask R-CNN) | 1 | 0.213 [0.185, 0.244] | 0.439 [0.402, 0.478] | 0.672 | n/a | 0.810 | 0.76 + detector |
| Cellpose cyto2 zero-shot | 1 | 0.039 [0.031, 0.049] | 0.114 | 0.244 | 0.759 | 0.580 | 1.10 |
| SAM ViT-B (automático) | 1 | 0.023 [0.020, 0.026] | 0.070 | 0.277 | n/a | 0.632 | 29.5 |
| Otsu + watershed | 1 | 0.021 [0.017, 0.024] | 0.077 | 0.399 | n/a | 0.726 | 0.32 |
| *SAM ViT-B (cajas GT, oráculo)* | 1 | *0.339 [0.308, 0.370]* | *0.607* | *0.832* | n/a | *0.907* | 1.15 |

\* Latencia de la semilla 2; la semilla 0 está inflada (ver desviación 7). «n/a» indica que el modelo no produce un mapa de probabilidad de píxel natural, así que el AUC no se define.

La varianza entre semillas es pequeña frente a las diferencias entre modelos (DE del AP medio de test):

| Modelo | DE del AP entre semillas |
|---|---|
| Cellpose fine-tuned | 0.0015 |
| Mask R-CNN | 0.0041 |
| U-Net++ | 0.0079 |
| Hover-Net | 0.0106 |

## Inferencia estadística

- **Diferencias globales:** la prueba de Friedman sobre los 8 modelos comparables (sin el oráculo) da p = 4 × 10⁻⁹³. La diferencia crítica de Nemenyi es CD = 1.13 rangos (`book/figures/seg_cd_diagram.png`).
- **Cellpose fine-tuned es el mejor**, con diferencia significativa tras Holm frente a todos los demás:
  - frente a Mask R-CNN: ΔAP = +0.040, p_Holm = 0.001, δ de Cliff = 0.15;
  - frente a Hover-Net: +0.054;
  - frente a U-Net++: +0.065.

  La ventaja sobre Mask R-CNN supera el efecto mínimo relevante (δ = 0.03), y lo hace con IC.
- **Mask R-CNN, Hover-Net, U-Net++ y SAM con cajas de Mask R-CNN forman un grupo prácticamente equivalente.** Sus diferencias por pares son de 0.005 a 0.025 de AP, todas por debajo de δ:
  - Hover-Net vs U-Net++: p_Holm = 0.13;
  - Mask R-CNN vs Hover-Net: p_Holm = 0.13;
  - Mask R-CNN vs U-Net++: p_Holm = 0.027 (significativa).

  **Modelo mixto con intercepto aleatorio por `sample_id`** (referencia U-Net++): Mask R-CNN queda en +0.025 [−0.002, 0.051], p = 0.067. Es decir, la diferencia Mask R-CNN – U-Net++ deja de ser significativa al modelar la correlación intra-placa. Cellpose fine-tuned se mantiene en +0.065 [0.038, 0.091], p < 0.001.
- **Otsu y SAM automático no se distinguen entre sí** (p_Holm = 0.22). Ambos quedan muy por debajo de todos los modelos entrenados.

## H2: ¿saturan las métricas de píxel? (confirmada en lo que se puede contrastar)

En los cuatro modelos con mapa de probabilidad, el AUC-ROC de píxel es > 0.95:

| Modelo | AUC-ROC de píxel | AP |
|---|---|---|
| Cellpose fine-tuned | 0.983 | 0.283 |
| Hover-Net | 0.982 | 0.230 |
| U-Net++ | 0.979 | 0.218 |
| Cellpose zero-shot | 0.759 | 0.039 |

Los tres primeros están a menos de 0.005 de AUC entre sí, mientras su AP difiere en 0.065, y Cellpose zero-shot es el único bajo 0.95. En el Dice, el orden incluso se invierte: Hover-Net (0.783) > U-Net++ (0.745) > Cellpose fine-tuned (0.716), cuando por AP Cellpose es el mejor. La métrica de píxel premia cubrir bien el primer plano, no separar instancias, que es lo que mide el AP. La correlación de Spearman entre los rankings por AUC y por AP se calcula solo con 4 modelos (`h2.json`), así que su valor no es concluyente. La evidencia principal de H2 es la saturación y la inversión del orden por Dice.

## H3: el ranking cambia por tipo celular (confirmada)

AP medio por tipo celular (`por_tipo.csv`):

| Modelo | astro | cort | shsy5y |
|---|---|---|---|
| Cellpose fine-tuned | 0.105 | **0.390** | **0.214** |
| Mask R-CNN | **0.107** | 0.346 | 0.145 |
| Hover-Net | 0.050 | 0.336 | 0.164 |
| U-Net++ | 0.071 | 0.321 | 0.130 |
| SAM (cajas Mask R-CNN) | 0.090 | 0.316 | 0.105 |

- El orden no es idéntico en los tres tipos, así que H3 no se refuta.
- En **astro**, Mask R-CNN es el mejor, empatado con Cellpose, y Hover-Net cae al sexto lugar.
- En **shsy5y**, Hover-Net supera a Mask R-CNN.
- **Mecanismo:** astro tiene células grandes, de forma irregular y con prolongaciones (área mediana de 665 px), donde las cajas del detector ayudan. shsy5y es denso (337 células por imagen, el 80 % en contacto), donde los métodos de mapa denso (Hover-Net, Cellpose) separan mejor las células que se tocan.
- **Implicación:** el AP global, dominado en número de imágenes por cort, oculta que **ningún modelo resuelve astro** (AP ≤ 0.11).

## Taxonomía de errores

Fracción de cada tipo de error sobre el total de errores, en test (`taxonomia.csv`, `book/figures/seg_taxonomia.png`):

| Modelo | Omitidas | Falsas | Fusionadas | Divididas | Borde impreciso |
|---|---|---|---|---|---|
| Cellpose fine-tuned | 0.34 | 0.08 | 0.16 | 0.03 | 0.40 |
| Mask R-CNN | **0.68** | 0.06 | 0.07 | 0.01 | 0.18 |
| Hover-Net | 0.08 | 0.26 | 0.19 | 0.08 | 0.40 |
| U-Net++ | 0.09 | 0.11 | **0.21** | 0.03 | **0.56** |
| SAM automático | 0.32 | **0.57** | 0.02 | 0.01 | 0.09 |

- **Mask R-CNN** falla sobre todo por **omisión**: el 68 % de sus errores son células no detectadas, aun con *anchors* de 16 px y 1 000 detecciones por imagen.
- **U-Net++** falla por **fusión y borde**: el 21 % de sus errores son fusiones y el 56 % bordes imprecisos. Es coherente con la ablación sin clase borde (abajo).
- **SAM automático** sobresegmenta fondo y textura, y el 57 % de sus errores son detecciones falsas.
- **Cellpose fine-tuned** es el más equilibrado. Su error dominante es el borde impreciso, un error que el AP a umbrales altos (0.75–0.95) castiga más que las omisiones.

## Ablaciones de U-Net++ (3 semillas, pareadas por imagen)

Cada fila compara la variante con U-Net++ completo, pareando por imagen. p_Holm es el valor ajustado por Holm.

| Variante vs U-Net++ completo | ΔAP [IC 95 %] | d de Cohen pareado | p_Holm |
|---|---|---|---|
| Sin h-maxima (marcadores por componentes conexas) | −0.019 [−0.023, −0.015] | −1.00 | < 0.001 |
| Sin clase borde | −0.021 [−0.031, −0.011] | −0.45 | < 0.001 |
| Solo CE (sin Dice) | −0.006 [−0.014, +0.001] | −0.19 | 0.022 |
| Sin aumentación | **+0.007 [+0.004, +0.011]** | +0.41 | < 0.001 |
| Con TTA diedral (8 transformaciones) | +0.003 [+0.001, +0.005] | +0.31 | 0.005 |

- **H-maxima y clase borde** son los componentes que más aportan, y lo hacen de forma consistente en casi todas las imágenes: el d de Cohen pareado de h-maxima es −1.0. Aun así, cada uno aporta unos 0.02 de AP, **por debajo de δ = 0.03**: son estadísticamente claros pero prácticamente modestos.
- **El término Dice no aporta de forma relevante.** Su IC incluye 0, aunque Holm lo marque.
- **Resultado negativo:** quitar la aumentación **mejora** ligeramente el AP (+0.007). Interpretación: con 432 imágenes de un único microscopio y un test de la misma distribución, la aumentación fotométrica (contraste, brillo y ruido) no aporta información nueva y regulariza de más. El beneficio esperado se vería ante cambio de dominio, que esta partición no mide.
