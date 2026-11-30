# Discusión, limitaciones y conclusiones

## Hipótesis pre-registradas

| Hipótesis | Veredicto | Evidencia |
|---|---|---|
| H1. El preentrenamiento supera a U-Net++ desde cero con ≤ 25 % de los datos | **No contrastada** | No hubo variante preentrenada ni curva de fracción de datos (desviación 2). Evidencia indirecta: los modelos con preentrenamiento (Cellpose fine-tuned, Mask R-CNN y Hover-Net con encoder ImageNet) superan a U-Net++ con el 100 % de los datos, pero solo Cellpose lo hace por más de δ. |
| H2. Las métricas de píxel saturan; el AP discrimina | **Confirmada** (con 4 modelos) | AUC-ROC > 0.97 en los tres mejores modelos con mapa de probabilidad, separados por < 0.005, mientras su AP difiere en 0.065. El Dice invierte el orden respecto al AP. |
| H3. El ranking cambia por tipo celular | **Confirmada** | En astro gana Mask R-CNN; en shsy5y, Hover-Net supera a Mask R-CNN; Cellpose fine-tuned gana en cort y shsy5y. |
| H4. DistilBERT vs TF-IDF + XGBoost no difieren | **Refutada** | ΔF1 = +0.102, por encima de δ; p_Holm de McNemar = 2 × 10⁻⁷ y de Nadeau–Bengio = 0.003. Pero DistilBERT frente al mejor modelo clásico, NB-SVM, solo gana +0.020 (< δ). |
| H5. DistilBERT queda sobreconfiado y la temperatura reduce el ECE a la mitad | **Refutada** | T < 1 en las 5 semillas (0.92–0.96): está *sub*confiado. La temperatura baja el ECE de 0.076 a 0.060, no a la mitad, y la exactitud no cambia. |

**El resultado más inesperado** es doble. En segmentación, quitar la aumentación *mejora* U-Net++. En NLP, un clasificador lineal sobre n-gramas (NB-SVM) queda a 0.02 de F1 de DistilBERT. Y TF-IDF + LR clasifica *mejor* con solo las primeras 8 palabras (el cargo) que con la hoja de vida completa.

## Comparación final y decisión

**Segmentación: Cellpose cyto2 fine-tuned.**
- Es el mejor por AP (0.283 [0.250, 0.319]), con diferencia significativa y por encima de δ frente a Mask R-CNN.
- Es el más estable entre semillas (DE = 0.0015) y tiene una latencia moderada (0.77 s por imagen en GPU).
- **Condiciones de validez:** mismo microscopio y protocolo; tipos cort, shsy5y o astro; imágenes enfocadas. La decisión deja de valer:
  - ante un tipo celular nuevo (LOCO: el AP cae entre un 65 % y un 75 %);
  - si el desenfoque supera σ ≈ 1 px (curva de deriva);
  - si el objetivo prioritario es astro, donde Mask R-CNN empata con Cellpose (0.107 frente a 0.105).

**NLP: depende del criterio.**
- Por rendimiento puro gana DistilBERT (F1 0.794 [0.764, 0.841] por consenso).
- NB-SVM (0.774) queda a +0.020 de DistilBERT, una diferencia por debajo del efecto mínimo relevante pre-registrado. A cambio, entrena en 8 s en CPU frente a ~5 min en GPU, infiere sin GPU, es interpretable (pesos por n-grama) y no depende del título.
- Se despliega **NB-SVM**.

**Análisis multicriterio** (pesos justificados: rendimiento 0.4, costo y latencia 0.2, robustez 0.2, interpretabilidad y equidad 0.2; cada criterio normalizado de 0 a 1 entre los dos candidatos):

| Criterio | DistilBERT | NB-SVM |
|---|---|---|
| Rendimiento (F1 macro) | 1.0 | 0.0 (−0.02) |
| Costo y latencia | 0.0 | 1.0 |
| Robustez: degradación con texto truncado o ruidoso | 0.5 (no medida) | 0.5 |
| Interpretabilidad y auditabilidad | 0.0 | 1.0 |
| **Puntaje ponderado** | **0.50** | **0.50** |

Con estos pesos hay empate. Si el peso del rendimiento sube por encima de 0.4, gana DistilBERT; por debajo, NB-SVM. Como la ventaja de DistilBERT es menor que δ, preferimos el modelo auditable: en un contexto de reclutamiento, poder explicar una decisión pesa más que 0.02 de F1.

**Costo total de propiedad (estimado):**
- Segmentación: ~0.5 h de GPU para reentrenar Cellpose y ~0.8 s por imagen.
- NB-SVM: segundos de CPU.
- DistilBERT: ~0.6 h de GPU por reentrenamiento y GPU para servir con baja latencia.
- En los tres casos domina el costo de **anotación** para reentrenar ante deriva: re-anotar un tipo celular nuevo cuesta horas de experto por imagen.

## Equidad y riesgo (contexto de reclutamiento)

- **Pruebas contrafactuales:** intercambiar los pronombres (he ↔ she, his ↔ her, mr ↔ ms) en los 16 documentos de test que los contienen no cambió ninguna etiqueta del modelo servido. La probabilidad máxima varió en promedio 0.0004.
- **Límite de la prueba:** con 16 documentos su poder es bajo, porque el texto está mayoritariamente anonimizado. No hay atributos protegidos etiquetados, de modo que no se pueden calcular la paridad demográfica, la igualdad de oportunidades ni la razón de impacto dispar por subgrupo.
- **Tensiones:** con tasas base distintas por grupo, la paridad demográfica, la igualdad de probabilidades y la calibración por grupo no pueden cumplirse a la vez (Kleinberg et al., 2016; Chouldechova, 2017). Hay que elegir qué error importa más.
- **Marco regulatorio:** la selección de personal se considera de **alto riesgo** en marcos como el Reglamento Europeo de IA (Anexo III). Este marco exige gestión de riesgos, calidad y gobernanza de datos, transparencia hacia los candidatos, supervisión humana efectiva y registro de decisiones.
- **¿Debería usarse automáticamente para decidir sobre personas? No.**
  - El modelo clasifica la *categoría profesional* de una hoja de vida, no la idoneidad de un candidato.
  - Las etiquetas tienen un 13 % de ruido estimado y hay categorías solapadas.
  - El atajo del título muestra que un modelo puede acertar por razones superficiales.
- **Salvaguardas mínimas para un uso de apoyo (enrutar hojas de vida a un reclutador):**
  1. Decisión final siempre humana.
  2. Derivar a revisión los casos de baja confianza (clasificación selectiva).
  3. Auditorías contrafactuales periódicas con más atributos (nombres, edad, nacionalidad).
  4. Monitoreo de deriva con la política del capítulo de MLOps.
  5. Explicación por n-gramas disponible para cada predicción.
  6. Registro y derecho a impugnación.

## Amenazas a la validez

- **Interna:**
  - HPO solo en U-Net++ (4 trials); el resto de los modelos de segmentación usa configuraciones fijas. Hover-Net, Mask R-CNN y Cellpose podrían mejorar con su propio HPO, así que el ranking favorece a los modelos con buenas configuraciones por defecto.
  - En NLP, 10 trials sin validación anidada.
  - La reanudación de Mask R-CNN s0 tras su degradación de velocidad.
- **Externa:**
  - Un único microscopio y un único portal de empleo.
  - Test de la misma distribución. LOCO y deriva muestran que el rendimiento no se transfiere.
- **De constructo:**
  - El AP a umbrales altos castiga los bordes imprecisos más que las omisiones. Para conteo celular, el MAE del conteo sería más relevante.
  - En NLP, la etiqueta es la categoría del portal, no la idoneidad del candidato.
- **De conclusión estadística:**
  - 87 imágenes de test, con correlación intra-placa: el modelo mixto cambia la conclusión Mask R-CNN vs U-Net++.
  - 3 a 5 semillas.
  - La t de Nadeau–Bengio está pensada para remuestreos de la partición. Aquí las semillas comparten la partición, y la corrección resulta conservadora.
  - Los modelos deterministas (TF-IDF + LR, NB-SVM) tienen DE = 0 entre semillas. Su IC solo refleja el muestreo de documentos.

## Autoevaluación tipo revisión por pares

1. **«La comparación de segmentación no es justa: solo U-Net++ tuvo HPO.»**
   Es cierto, y se declara (desviación 3). Mitigación parcial:
   - Los modelos sin HPO usan configuraciones derivadas del EDA (*anchors*, `max_per_img`, diámetro).
   - Su post-proceso sí se ajustó en validación.
   - El ganador (Cellpose fine-tuned) no tuvo HPO, así que el sesgo opera *en contra* de la conclusión principal, no a favor.
2. **«H1, la hipótesis central sobre preentrenamiento, quedó sin contrastar.»**
   Es cierto. El presupuesto de GPU (~18 h efectivas) no alcanzó para la curva de fracción de datos con dos variantes de U-Net++, que habría costado ~15 h adicionales. Se reconoce como la principal limitación.
3. **«Con 87 imágenes y correlación por placa, los p-valores de Wilcoxon son optimistas.»**
   Por eso se ajustó el modelo mixto por `sample_id`. Las conclusiones principales (Cellpose > resto; Otsu y SAM automático muy por debajo) se mantienen. La diferencia Mask R-CNN vs U-Net++ no se mantiene, y se reporta como no concluyente.
4. **«El atajo del título invalida los resultados de NLP.»**
   Se cuantificó. TF-IDF + LR sí depende del título (con 8 palabras supera al documento completo), pero NB-SVM pierde solo 0.026 de F1 al quitarlas y con solo ellas cae a 0.30: usa el contenido. No se midió en DistilBERT, porque sus pesos no estaban disponibles en esta máquina.
5. **«Las conclusiones de equidad son débiles.»**
   Sí. Solo 16 documentos tienen pronombres y no hay atributos protegidos etiquetados. No afirmamos que el modelo sea equitativo; afirmamos que no se detectó sensibilidad a los pronombres con poder limitado. Por eso recomendamos no usarlo para decisiones automáticas.

## Declaración de uso de asistentes de IA

- **Qué:** se usó un asistente de IA de código (Claude Code, de Anthropic) para escribir y depurar los scripts de entrenamiento y evaluación, la cola de ejecución, la API, el CI, los análisis estadísticos y borradores de los capítulos.
- **Cómo se verificó:**
  - Las utilidades de métricas y estadística tienen pruebas unitarias con casos conocidos (`tests/`).
  - Cada script se probó primero en modo `--prueba` con pocas imágenes.
  - Las cifras del libro salen de archivos generados (`outputs/`), no de texto escrito a mano.
  - Los valores de los ejercicios a mano se verificaron con diferencias finitas.
  - Los autores revisaron los resultados y responden íntegramente por lo entregado.
- **Lo que hicieron los autores:** [COMPLETAR: qué partes diseñaron y decidieron ustedes, por ejemplo el pre-registro, el alcance o la revisión de resultados].

## Conclusiones

- **Segmentación:**
  - El mejor modelo es Cellpose fine-tuned (AP 0.283).
  - Mask R-CNN, Hover-Net y U-Net++ son prácticamente equivalentes entre sí.
  - SAM sin prompts y el baseline clásico no sirven en esta modalidad.
  - Ningún modelo resuelve astro (AP ≤ 0.11), y todos colapsan ante un desenfoque leve o un tipo celular no visto.
- **NLP:**
  - DistilBERT es el mejor, pero un NB-SVM queda a menos de δ con una fracción del costo.
  - El conjunto contiene un atajo léxico fuerte que un baseline lineal aprovecha.
- **Con el doble de presupuesto:** HPO para todos los modelos de segmentación, la curva de fracción de datos para H1, 5-fold y validación anidada en NLP, y auditoría de atajos en DistilBERT.
- **Con la mitad:** se habría prescindido de SAM automático (29 s por imagen y un AP inútil) y de las ablaciones de U-Net++, sin cambiar la decisión final.
