# Despliegue, monitoreo y gobernanza

## Servicio de inferencia

- **API** (`app/main.py`, FastAPI): expone `/health`, `/ready`, `/model_info`, `/predict_text` y `/predict_image`.
  - Las entradas se validan con Pydantic: texto de 1 a 50 000 caracteres; la imagen debe ser decodificable y de ≤ 2048² px.
  - Cada respuesta incluye un `request_id`, la latencia y la versión del modelo. El registro es JSON por línea.
  - Si falta un artefacto, `/ready` y el endpoint correspondiente responden 503 en vez de fallar al iniciar.
- **Modelos servidos** (`scripts/exportar_modelos.py`):
  - Imagen: Cellpose cyto2 fine-tuned s0, AP test 0.283, el mejor modelo de segmentación.
  - Texto: NB-SVM, F1 macro test 0.774, el mejor modelo que corre en CPU.

  DistilBERT (0.794) no se sirve. Su ventaja de +0.02 de F1 está por debajo de δ = 0.03, y exigiría GPU o mucha más latencia y una imagen de varios GB; además, sus pesos no se versionan.
- **Prueba de humo local** con los artefactos reales:
  - `/predict_text` (NB-SVM) responde con p50 = 12.8 ms y p95 = 21.1 ms por documento en CPU.
  - `/predict_image` responde en 7.3 s por imagen en CPU, con 183 instancias frente a 247 de la referencia en la imagen probada.
- **Docker** (`Dockerfile`): imagen multi-etapa sobre `python:3.11-slim`, con usuario no root, dependencias bloqueadas (`requirements-api.lock`, torch CPU) y `HEALTHCHECK`. No incluye datos de entrenamiento (`.dockerignore` excluye `outputs/`, `notebooks/` y `seg/`).
- **CI** (`.github/workflows/ci.yml`):
  - Trabajo 1: ruff (errores reales: pyflakes y sintaxis), seguido de pytest (19 pruebas: RLE, métricas con casos conocidos, estadística, calibración, deriva, particiones sin fuga, determinismo con semilla, y esquema, validación y 503 de la API con modelos falsos).
  - Trabajo 2: construcción de la imagen, prueba de humo con `curl` a `/health`, `/ready` y `/predict_text`, y auditoría `pip-audit`.
  - **Verificado en CI** (corrida 46510707291): las pruebas pasan en 32 s, y la imagen se construye y responde a la prueba de humo (`/health`, `/ready`, `/predict_text`) en 7 min. La imagen no se construyó localmente, porque la máquina de experimentos no tiene Docker.

**Lo que no se hizo:** registro de modelos en MLflow o W&B, DVC, exportación a ONNX y cuantización, y pruebas de carga con Locust. El seguimiento de experimentos se hace con un `run.json` por corrida (configuración, semilla, versiones, tiempos, VRAM), un hash del artefacto en `/model_info` y particiones congeladas en CSV versionado.

## Experimento de deriva (RQ8)

**Protocolo** (`scripts/deriva.py`):
- Test se divide en dos mitades disjuntas: «referencia» y «flujo».
- Se toman ventanas de 30 ejemplos de la mitad «flujo» y se les inyecta una deriva de intensidad α ∈ {0.1, …, 1}.
- **Detector:** el máximo de los estadísticos KS entre referencia y ventana, sobre señales de covariables y de predicción. El umbral es el percentil 95 del puntaje sin deriva, calibrado con 200 ventanas independientes de las 200 que miden las falsas alarmas.
- **Retardo:** en un flujo de 40 ventanas, las 5 primeras van sin deriva y desde ahí α crece linealmente; se mide la primera ventana que supera el umbral (50 réplicas).

**Texto** (modelo servido NB-SVM; señales: número de palabras, tasa OOV, confianza máxima y entropía):

| Deriva | AUC del detector con α = 0.1 / 0.2 / ≥ 0.3 | Falsas alarmas | Retardo mediano (p90) | F1 macro con α = 0 / 0.3 / 0.5 / 0.7 |
|---|---|---|---|---|
| Vocabulario (fracción α de palabras fuera del vocabulario) | 1.00 / 1.00 / 1.00 | 6.0 % | 1 ventana (1) | 0.774 / 0.726 / 0.656 / 0.526 |
| Longitud (se conserva solo la fracción 1 − α inicial) | 0.85 / 0.99 / 1.00 | 9.0 % | 2 ventanas (5) | 0.774 / 0.773 / 0.741 / 0.698 |

- El detector alerta **antes** de que la métrica caiga de forma relevante. Con α = 0.2 de vocabulario el poder ya es del 100 % y el F1 ha caído solo 0.037.
- La tasa de falsas alarmas (6–9 %) supera el 5 % nominal. Las ventanas se remuestrean de una mitad de test pequeña (186 documentos), y el umbral empírico es inestable con 200 réplicas.
- **Hallazgo lateral:** truncar el documento casi no afecta al F1 hasta α = 0.5. Con TF-IDF + LR (modelo servido inicialmente), conservar solo las 5 primeras palabras daba un F1 *mayor* que con el documento completo (0.647 frente a 0.619). Esto reconfirma el atajo del título.

**Imagen** (U-Net++ s0; señales: varianza del Laplaciano, DE de intensidad, fracción de primer plano predicha y número de instancias): ver la tabla `outputs/deriva/imagen_*` y la figura `book/figures/deriva_imagen.png`. Resumen:

| Deriva | AUC del detector con α = 0.1 / 0.2 / ≥ 0.3 | Falsas alarmas | Retardo mediano (p90) | AP con α = 0 / 0.2 / 0.3 / 0.5 / 1 |
|---|---|---|---|---|
| Desenfoque (σ = 3α px) | 0.42 / 1.00 / 1.00 | 3.5 % | 5 ventanas (5) | 0.224 / 0.200 / 0.147 / 0.044 / 0.007 |
| Ruido gaussiano (sd = 25α) | 0.62 / 0.995 / 1.00 | 6.5 % | 3.5 ventanas (5) | 0.224 / 0.215 / 0.200 / 0.176 / 0.127 |

- **El desenfoque leve no se detecta, pero tampoco daña.** Con α = 0.1 (σ = 0.3 px) el detector no distingue la ventana (AUC 0.42), y el AP tampoco cambia (0.222).
- **Desde σ = 0.6 px el poder es del 100 %.** El AP ha caído 0.024 en ese punto, por debajo de δ, así que el monitor alerta antes de que la caída sea relevante. Esto importa, porque con σ = 1.5 px el AP ya colapsa a 0.044.
- **Con ruido** la detección es casi igual de temprana, y la degradación es más gradual.
- **Retardo:** de 3.5 a 5 ventanas. En el flujo gradual, α crece unos 0.03 por ventana, de modo que la alerta llega con α ≈ 0.15, todavía en la zona donde la métrica se mantiene.

## Política de alerta y reentrenamiento (propuesta)

1. **Alerta** cuando el puntaje KS supere el umbral en 2 ventanas consecutivas. Esto reduce la tasa de falsas alarmas observada (6–9 %) a < 1 % si las ventanas son independientes, a cambio de una ventana de retardo.
2. **Diagnóstico:** se identifica qué señal disparó la alerta. Una señal de covariables sola (longitud, OOV, desenfoque) indica deriva de entrada. Una señal de predicción (confianza, número de instancias) con covariables estables sugiere deriva de concepto, que debe confirmarse con etiquetas tardías.
3. **Reentrenamiento** solo si la métrica con etiquetas tardías cae más de δ = 0.03 frente a la registrada.
4. **Despliegue del modelo nuevo:**
   - primero en modo *shadow* durante una semana de tráfico;
   - luego *canary* al 10 %;
   - *rollback* automático si la tasa de errores o la latencia p95 empeora.

   Costo asumido: una falsa alarma cuesta una revisión humana; una deriva no detectada en el contexto de reclutamiento cuesta decisiones sesgadas. Por eso se prefiere la sensibilidad.

## Reproducibilidad

- `make reproduce` regenera desde las predicciones guardadas, sin reentrenar, todas las tablas, pruebas estadísticas, la calibración, la deriva y los artefactos del servicio.
- `make seg` y `make nlp` reentrenan los modelos; la cola de segmentación toma unas 18 h en una RTX 3060.
- Entorno: Python 3.11, torch 2.6.0 + cu124, Keras 3.15, cellpose 3.1.1.2, MMDetection 3.3 (entorno aparte) y scikit-learn 1.9.
- Semillas: 0, 1 y 2 (segmentación); 0 a 4 (NLP).
- Hardware: RTX 3060 Laptop de 6 GB y RTX 3050 de 6 GB (DistilBERT).
- Tiempo total de GPU: ~18 h de segmentación, ~1.5 h de modelos ligeros de NLP y ~0.6 h de DistilBERT.

No se midió la huella de carbono con `codecarbon`. Una estimación gruesa, con ~20 h de GPU a unos 115 W, es de ≈ 2.3 kWh. Con el factor de emisión del Sistema Interconectado Nacional colombiano para 2024, 0.220 kg CO₂e/kWh [UPME, s. f.], equivale a ≈ 0.5 kg CO₂e.
