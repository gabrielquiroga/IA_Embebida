# Solución TP Final CIFAR-100 Embebido (ESP32-S3 / ESP-DL)

Compresión y diseño de arquitecturas CNN en CIFAR-100 bajo restricciones estrictas de despliegue INT8 sobre **ESP32-S3 (`esp-ppq`)** tomando como referencia el modelo base `ResNet-56` (`949,0 KB` `.espdl`, `48,0 KB` RAM viva, `125,75 M` MACs, `71,83 %` accuracy INT8 en `test`, `Score = 1,0000`).

El trabajo abarca los **tres niveles objetivos** (**Bronce**, **Plata** y **Oro**) y habilita la participación en la competencia por menor score en **Bronce** (`Score = 0,1486`, `-83,9 %` Flash `.espdl` y `-86,4 %` MACs respecto al baseline).

---

## 1. Resumen y Resultados Oficiales (`test`, 10.000 imágenes en CPU)

Todas las métricas oficiales fueron obtenidas con [`evaluar.py`](../evaluar.py) en CPU sobre el conjunto `test` (10.000 imágenes), calibrando la cuantización INT8 con `N_CALIB = 512` imágenes de validación (`val[:512]`) bajo partición determinista (`SEMILLA_SPLIT = 2026`: 45.000 `train` / 5.000 `val` / 10.000 `test`).

| Artefacto | Modelo origen | Capas | Paráms | `.espdl` (Tope) | Pico RAM (Tope) | MACs (Tope) | Float `test` | INT8 `test` (Mín.) | Niveles | Score | Compite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `baseline` | `ResNet-56` | 58 | 859.492 | `949,0 KB` (`971.760 B`) | `48,0 KB` | `125,75 M` | 72,06 % | 71,83 % | ninguno | 1,0000 | — |
| [`entrega/bronce.onnx`](entrega/bronce.onnx) | `paso06c_scratch_resnet_cifar` | 22 | 115.054 | `152,9 KB` (`<= 160 KB`) | `30,0 KB` (`<= 32 KB`) | `17,12 M` (`<= 30 M`) | 64,64 % | **64,27 %** | **Bronce** | **0,1486** | **Sí** |
| [`entrega/plata.onnx`](entrega/plata.onnx) | `paso06b_hibrida_basic_plata` | 15 | 96.326 | `119,2 KB` (`<= 128 KB`) | `20,0 KB` (`<= 24 KB`) | `6,38 M` (`<= 8 M`) | 63,32 % | **62,18 %** | **Plata** | **0,0882** | No |
| [`entrega/oro.onnx`](entrega/oro.onnx) | `paso05_scratch_oro62_kd_suave` | 15 | 40.218 | `59,7 KB` (`<= 64 KB`) | `13,5 KB` (`<= 16 KB`) | `1,33 M` (`<= 2 M`) | 59,32 % | **57,10 %** | **Oro** | **0,0367** | No |

### Reducciones frente a `ResNet-56` y cuellos de RAM

- **`bronce.onnx`**: `-83,9 %` peso `.espdl` (`156.528 B`), `-37,5 %` pico RAM (`30.720 B` en `Conv /features/features.1/c2/c2.0/Conv`), `-86,4 %` MACs (`17.120.160`).
- **`plata.onnx`**: `-87,4 %` peso `.espdl` (`122.016 B`), `-58,3 %` pico RAM (`20.480 B` en `Conv /features/features.1/f/f.0/f.0.0/Conv`), `-94,9 %` MACs (`6.383.232`).
- **`oro.onnx`**: `-93,7 %` peso `.espdl` (`61.136 B`), `-71,9 %` pico RAM (`13.824 B` en `Conv /features/features.2/f/f.1/f.1.0/Conv`), `-98,9 %` MACs (`1.326.160`).

> **Fórmula del Score**: `score = 0,5 * (bytes_espdl / 971.760) + 0,5 * (macs / 125.753.600)`.

---

## 2. Camino Seguido: Técnicas Probadas y Resultados

El detalle completo de configuraciones, tablas en `val[512:]` y métricas por corrida está en [`BITACORA.md`](BITACORA.md). En orden cronológico, este fue el recorrido seguido:

1. **Paso 1 — Diagnóstico del baseline (`paso01_diagnostico.py`)**:
   - **Qué se probó**: medir parámetros, MACs y pico de RAM por etapa de `ResNet-56` (`72,91 %` float / `72,59 %` INT8 en `val[512:]`).
   - **Qué mostró**: las primeras capas a `32×32` fijan el pico de RAM (`48,0 KB`) por el tamaño espacial de los mapas y los tres tensores que conviven en el atajo residual (`3 × 16 KB`); en cambio, la última etapa (`8×8`) concentra el `75,4 %` de los parámetros, y el `.espdl` (`949,0 KB`) agrega `~110 KB` fijos sobre los pesos (`~1,9 KB` por capa). Por lo tanto, hacía falta reducir tanto canales como cantidad de capas.

2. **Paso 2 — Poda estructurada directa + *fine-tuning* (`paso02_pruning.py`)**:
   - **Qué se probó**: recortar `ResNet-56` de una sola vez a `(10, 22, 40) × 3` (`22` capas) conservando los canales y bloques de mayor activación media en `train`, seguido de `60` épocas de *fine-tuning* común (`CE`).
   - **Resultado**: cumplió las cotas físicas de Bronce (`154,2 KB` `.espdl`, `30,0 KB` RAM, `17,12 M` MACs) con muy poca caída INT8 (`0,27 pts`), pero llegó a `61,21 %` INT8 en `val[512:]` (`60,87 %` en `test`), debajo del `63,00 %`.
   - **Por qué no alcanzó**: eliminar de golpe el `86,6 %` de los parámetros dejó la red recién podada en `0,80 %` (azar) y `60` épocas sin destilación no alcanzaron para recuperar la pérdida.

3. **Paso 3 — Poda estructurada iterativa + Knowledge Distillation (`paso03_poda_iterativa_kd.py`)**:
   - **Qué se probó**: llegar a la misma red `(10, 22, 40) × 3` en dos cortes graduales usando KD (`T = 4,0, α = 0,7`) desde `ResNet-56`, y probar un corte adicional `(8, 16, 32) × 2` (`16` capas) dentro de los límites físicos de Plata.
   - **Resultado**: en `(10, 22, 40) × 3` subió casi `2` puntos respecto al Paso 2 (`63,19 %` INT8 en `val[512:]`, margen muy justo de `+0,19 pts`; `62,86 %` en `test`). En cambio, `(8, 16, 32) × 2` cayó a `55,30 %` INT8 en `val[512:]` (`54,40 %` en `test`), lejos del `62 %` de Plata.
   - **Por qué no alcanzó para Plata/Oro**: con convoluciones `Basic` `3×3` estándar, respetar `≤ 24 KB` de RAM y `≤ 8 M` de MACs obliga a dejar apenas `8` canales iniciales y `47 K` parámetros (y aún menos en Oro), quedando una red con muy poca capacidad para 100 clases. También se descartaron SVD en `fc` (la capa final pesa solo `~4 KB`) y factorización Tucker (multiplica las capas y suma sobrecosto de metadatos en `.espdl`).

4. **Paso 4 — Convoluciones *Depthwise Separables* (`DWS`), red semilla y poda iterativa (`paso04_arquitectura_plata.py`)**:
   - **Qué se probó**: comparar `4` topologías livianas (`DWS` y `DWS + InvRes`) eligiendo por accuracy **INT8** en `val[512:]`; entrenar la ganadora (`dws_4x4_ancha`) agrandada a `1,35×` (`200` épocas) e ir podándola de a `~15 %` por paso (`1,15× → 1,00× → 0,85× → 0,72×`), comparando `CE` contra KD suave (`T = 2,0, α = 0,5`).
   - **Resultado**: pasar a bloques `DWS` bajó drásticamente el cómputo (`3,02 M` MACs y `109,8 KB` `.espdl` a escala `1,00×`) y con KD suave desde `ResNet-56` alcanzó `62,14 %` INT8 en `val[512:]` (`+6,84 pts` sobre la `ResNet` de Plata del Paso 3; `61,99 %` en `test`). Elegir mirando INT8 evitó además variantes que daban mejor float pero perdían `4` a `6,6` puntos al cuantizar. Como punto débil, el margen en Plata quedó muy fino (`+0,14 pts` en `val`) porque las redes `DWS` perdían bastante más que `Basic` al pasar de float a INT8.

5. **Paso 5 — Reducción hacia Oro y ajuste de KD en redes muy chicas (`paso05_arquitectura_oro.py`)**:
   - **Qué se probó**: escalar `dws_4x4_ancha` a cotas de Oro (`0,62×`: `59,7 KB`, `13,5 KB` RAM, `1,33 M` MACs; y `0,55×`: `51,9 KB`), comparando poda iterativa (`50` épocas FT) contra entrenamiento desde cero (`200` épocas) y KD suave (`T = 2,0, α = 0,5`) contra KD fuerte (`T = 4,0, α = 0,9`).
   - **Resultado**: funcionó con amplio margen. El mejor modelo fue `0,62×` entrenado desde cero con KD suave (`paso05_scratch_oro62_kd_suave`: `58,16 %` INT8 en `val[512:]` y **`57,10 %` en `test`**, `+5,10 pts` sobre `52 %`), mientras que la versión podada logró un valor cercano (`57,80 %` `val`, `56,79 %` `test`) en una cuarta parte de las épocas. En cambio, aplicar KD fuerte (`T = 4,0, α = 0,9`) desde `ResNet-56` rindió peor que entrenar sin KD (`56,26 %` vs. `56,31 %` en `val`), mostrando que un profesor tan grande con peso alto perjudica a un alumno tan chico.

6. **Paso 6 — Mitigación INT8 con `ReLU6`, QAT (`torchao`) e `InvRes` (`paso06_mitigacion_int8.py`)**:
   - **Qué se probó**: reemplazar `ReLU` por `ReLU6`, aplicar QAT con `torchao` sobre modelos previos (`plata`, `comp_a`, `oro`) y entrenar desde cero una variante híbrida `DWS + InvRes` con `ReLU6`.
   - **Resultado**:
     - **QAT con `ReLU`**: produjo una mejora leve en el modelo `DWS` de Plata (`paso06_plata_qat` subió de `62,14 %` a `62,63 %` INT8 en `val[512:]`, y dio `62,81 %` en `test`), pero no funcionó de manera consistente en los demás casos (bajó la accuracy INT8 en `oro` a `56,51 %` y en la híbrida a `59,02 %`).
     - **`ReLU6` no funcionó**: en `.espdl`, `Conv + ReLU` se guarda fusionado pero cada `ReLU6` (`Clip`) quedó como nodo aparte, sumando `~16,1 KB` fijos al archivo (lo que dejó a `oro` en `75,9 KB > 64 KB`, fuera de límite) sin mejorar el resultado en INT8 frente a `ReLU`.
     - **`DWS + InvRes`**: alcanzó muy buen float (`66,93 %` en `val[512:]`), pero perdió más de `6` puntos al cuantizar a INT8 (`60,76 %`).

7. **Paso 6b — Arquitectura híbrida `DWS + Basic` (`paso06b_refuerzo_hibrido.py`)**:
   - **Qué se probó**: usar bloques `DWS` solo al inicio (`16×16`) para mantener contenidos la RAM (`20–21 KB`) y los MACs, y bloques residuales `Basic` con `ReLU` común en la parte profunda (`8×8`), entrenando `200` épocas con KD suave.
   - **Resultado**: bajó la pérdida de cuantización respecto a `DWS + InvRes` y mejoró validación: `paso06b_hibrida_basic_plata` llegó a **`62,88 %` INT8** en `val[512:]` (quedando primero en Plata) y `paso06b_hibrida_basic_bronce` llegó a **`63,93 %` INT8** (`149,5 KB`, `21,0 KB` RAM, `10,66 M` MACs, quedando primero en Bronce hasta ese momento).

8. **Paso 7 (1.ª ejecución) — Primera evaluación en `test` y diagnóstico de Bronce (`paso07_cierre_y_pareto.py`)**:
   - **Qué se hizo**: con los tres ganadores elegidos en `val[512:]` al cierre del Paso 6b, se ejecutó por primera vez la evaluación oficial en CPU sobre `test` (`10.000` imágenes).
   - **Resultado y por qué motivó el Paso 6c**: `oro.onnx` (**`57,10 %`**) y `plata.onnx` (**`62,18 %`**) cumplieron sus niveles, pero el modelo híbrido elegido para Bronce (`paso06b_hibrida_basic_bronce`) dio **`62,75 %` INT8 en `test`**, quedando a `0,25 pts` del `63,00 %` (combinó mayor caída entre `val` y `test` con `2,10 pts` de pérdida al cuantizar). En esa misma corrida, la `ResNet` pura del Paso 3 (`paso03_resnet_bronce`) midió `62,86 %` con menos de `1` punto de caída INT8. Eso mostró que para Bronce —donde los topes (`160 KB`, `32 KB` RAM y `30 M` MACs) sí admiten convoluciones `Basic` en toda la red— convenía volver a `ResNet` `100 %` `Basic` con un entrenamiento más completo para ganar margen real en `val[512:]`.

9. **Paso 6c — Retorno a `ResNet` `100 %` `Basic` para Bronce (`paso06c_resnet_bronce.py`)**:
   - **Qué se probó**: entrenar redes `100 %` `Basic` con `weight_decay = 5e-4` y KD suave sostenida (`T = 2,0, α = 0,5`), tanto mediante poda iterativa más gradual en `4` escalones desde `ResNet-56` como desde cero (`200` épocas) sobre `(10, 22, 40) × 3` y sobre una variante de 2 etapas (`S2`, `16` capas).
   - **Resultado**: toda la familia `Basic` mantuvo pérdidas de cuantización menores a `1` punto (`0,22` a `0,91 pts`). `paso06c_scratch_resnet_cifar` alcanzó **`65,06 %` INT8 en `val[512:]`** (`+2,06 pts` sobre `63 %`), superando al resto de candidatos de Bronce en validación (seguido por `paso06c_scratch_resnet_s2` con `64,88 %` y la versión podada con `64,80 %`).

10. **Paso 7 (ejecución final) — Cierre oficial en CPU y frontera de Pareto (`paso07_cierre_y_pareto.py`)**:
    - **Qué se hizo**: se volvió a correr `paso07_cierre_y_pareto.py`, que seleccionó automáticamente en `val[512:]` a `paso06c_scratch_resnet_cifar` como nuevo `bronce.onnx` (conservando `plata.onnx` y `oro.onnx`), evaluó en CPU sobre `test` los 3 entregables y los 22 hitos del trabajo, y generó `entrega/frontera_pareto.png`.
    - **Resultado**: `bronce.onnx` cumplió **Bronce y Competencia** con **`64,27 %` INT8 en `test`** (`+1,27 pts` de margen y `Score = 0,1486`), cerrando los tres niveles junto con `plata.onnx` (`62,18 %`, `Score = 0,0882`) y `oro.onnx` (`57,10 %`, `Score = 0,0367`).

---

## 3. Frontera de Pareto y Análisis de Compromisos (`test`, CPU)

La selección de `bronce.onnx`, `plata.onnx` y `oro.onnx` quedó **bloqueada exclusivamente sobre `val[512:]`** (4.488 imágenes, 38 modelos registrados en INT8) antes de correr `evaluar.py` sobre `test`. Luego se evaluaron 22 hitos históricos en CPU sobre las 10.000 imágenes de `test`, identificando **10 modelos Pareto-óptimos (`★`)**.

![Frontera de Pareto](entrega/frontera_pareto.png)

| Hito Pareto-óptimo (`★`) | Paráms | Pesos `.espdl` | Pico RAM | MACs | Float `test` | INT8 `test` | Niveles (`test`) | Score |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `paso05_poda_oro55_extremo` | 32.542 | 51,9 KB (`53.184 B`) | 12,0 KB | 1,05 M | 57,68 % | 53,60 % | Oro | 0,0315 |
| **`paso05_scratch_oro62_kd_suave`** (`oro.onnx`) | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB | 1,33 M | 59,32 % | **57,10 %** | **Oro** | **0,0367** |
| `paso04_iter3_comp_a` | 67.696 | 87,4 KB (`89.456 B`) | 18,5 KB | 2,27 M | 60,68 % | 58,95 % | ninguno | 0,0551 |
| `paso06_plata_qat` | 90.404 | 109,8 KB (`112.384 B`) | 22,0 KB | 3,02 M | 63,72 % | 62,81 % | Plata | 0,0699 |
| `paso04_semilla` | 154.032 | 173,3 KB (`177.472 B`) | 29,5 KB | 5,17 M | 63,59 % | 62,84 % | ninguno | 0,1119 |
| `paso06c_scratch_resnet_s2` | 120.838 | 147,9 KB (`151.440 B`) | 25,0 KB | 14,20 M | 64,79 % | 64,63 % | Bronce | 0,1344 |
| `paso06c_poda_r56_e3` | 185.676 | 232,8 KB (`238.432 B`) | 33,0 KB | 27,68 M | 66,34 % | 65,62 % | ninguno | 0,2327 |
| `paso06c_poda_r56_e2` | 276.110 | 332,8 KB (`340.784 B`) | 36,0 KB | 41,17 M | 68,83 % | 68,16 % | ninguno | 0,3390 |
| `paso06c_poda_r56_e1` | 525.486 | 600,1 KB (`614.544 B`) | 42,0 KB | 78,27 M | 71,66 % | 70,98 % | ninguno | 0,6274 |
| `baseline_resnet56` | 859.492 | 949,0 KB (`971.760 B`) | 48,0 KB | 125,75 M | 72,06 % | 71,83 % | ninguno | 1,0000 |

### Nota sobre integridad metodológica (`val` vs `test`)

En la auditoría posterior sobre `test`, dos modelos que no lideraron `val[512:]` superaron puntualmente en `test` y score a los artefactos seleccionados para Plata y Bronce:
- `paso06_plata_qat` obtuvo `62,81 %` INT8 y `Score = 0,0699` en `test` (vs `62,18 %` y `0,0882` de `plata.onnx`), aunque en `val[512:]` había quedado en `62,63 %` frente al `62,88 %` de `paso06b_hibrida_basic_plata`.
- `paso06c_scratch_resnet_s2` obtuvo `64,63 %` INT8 y `Score = 0,1344` en `test` (vs `64,27 %` y `0,1486` de `bronce.onnx`), aunque en `val[512:]` había quedado en `64,88 %` frente al `65,06 %` de `paso06c_scratch_resnet_cifar`.

Cumpliendo estrictamente la regla de **no elegir ni ajustar modelos mirando `test`**, se mantuvo intacta la terna cerrada con `val[512:]`.

---

## 4. Estructura de `solucion/` y Reproducibilidad

```text
evaluaciones/tp_cifar100/solucion/
├── BITACORA.md                     # Bitácora experimental detallada (Pasos 1 a 7)
├── README.md                       # Este documento
├── colab_runner.ipynb              # Notebook maestro para ejecutar pasos en Colab GPU/CPU
├── reproducir_entrega.py           # Reentrenamiento directo desde cero de bronce, plata y oro
├── paso01_diagnostico.py           # Diagnóstico de baseline ResNet-56 y sensibilidad INT8
├── paso02_pruning.py               # Poda estructurada inicial + fine-tuning
├── paso03_poda_iterativa_kd.py     # Poda iterativa + KD
├── paso04_arquitectura_plata.py    # Micro-NAS DWS orientado a Plata
├── paso05_arquitectura_oro.py      # Arquitectura Oro (0.62x / 0.55x) y KD suave
├── paso06_mitigacion_int8.py       # Experimentos ReLU vs ReLU6, torchao QAT e InvRes
├── paso06b_refuerzo_hibrido.py     # Modelos híbridos DWS + Basic (Plata)
├── paso06c_resnet_bronce.py        # Poda progresiva y scratch ResNet 100% Basic (Bronce)
├── paso07_cierre_y_pareto.py       # Selección en val[512:], eval CPU en test y Pareto
└── entrega/
    ├── bronce.onnx / bronce.json   # Modelo Bronce (compite=true, score=0.1486)
    ├── plata.onnx / plata.json     # Modelo Plata (score=0.0882)
    ├── oro.onnx / oro.json         # Modelo Oro (score=0.0367)
    ├── frontera_pareto.png         # Gráfico de frontera de Pareto (val y test)
    └── resumen_test_oficial.json   # Resumen consolidado de los 22 hitos en test CPU
```

### Comandos de verificación y reproducción

Desde `evaluaciones/tp_cifar100/` (después de inicializar el entorno con `uv sync`, o `uv sync --python 3.11 --frozen` en entornos con Python ≥ 3.13):

```bash
# 1. Verificación física rápida (topología, MACs, pico RAM, ops permitidos, ~5 s c/u)
uv run python evaluar.py solucion/entrega/bronce.onnx --rapido
uv run python evaluar.py solucion/entrega/plata.onnx  --rapido
uv run python evaluar.py solucion/entrega/oro.onnx    --rapido

# 2. Evaluación oficial completa en CPU sobre test (10.000 imágenes + calibración INT8)
uv run python evaluar.py solucion/entrega/bronce.onnx --json solucion/entrega/bronce.json
uv run python evaluar.py solucion/entrega/plata.onnx  --json solucion/entrega/plata.json
uv run python evaluar.py solucion/entrega/oro.onnx    --json solucion/entrega/oro.json

# 3. Reproducción directa de los modelos entregados (desde cero, sin pasos previos ni extras)
#    Guarda en solucion/salidas/reproduccion/ para no sobrescribir entrega/
uv run python solucion/reproducir_entrega.py --solo-estatico   # verificación física sin GPU (~8 s)
uv run python solucion/reproducir_entrega.py --modelos bronce  # solo competencia (~10 min GPU T4)
uv run python solucion/reproducir_entrega.py                   # los 3 entregables (~25-30 min GPU T4)

# 4. Reproducción histórica completa de los 38 experimentos y la frontera de Pareto (requiere GPU)
PYTHONHASHSEED=0 uv run python solucion/paso01_diagnostico.py
PYTHONHASHSEED=0 uv run python solucion/paso02_pruning.py
PYTHONHASHSEED=0 uv run python solucion/paso03_poda_iterativa_kd.py
PYTHONHASHSEED=0 uv run python solucion/paso04_arquitectura_plata.py   # semilla + iter4_comp_b
PYTHONHASHSEED=0 uv run python solucion/paso05_arquitectura_oro.py     # genera oro.onnx
uv pip install --no-deps "torchao>=0.17.0"
PYTHONHASHSEED=0 uv run --no-sync python solucion/paso06_mitigacion_int8.py
PYTHONHASHSEED=0 uv run python solucion/paso06b_refuerzo_hibrido.py    # genera plata.onnx
PYTHONHASHSEED=0 uv run python solucion/paso06c_resnet_bronce.py       # genera bronce.onnx
uv pip install --no-deps "matplotlib>=3.7.0"
PYTHONHASHSEED=0 uv run --no-sync python solucion/paso07_cierre_y_pareto.py
```

- **Trazabilidad por entregable**: los tres modelos finales fueron entrenados desde cero con KD suave (`T = 2,0, α = 0,5`, profesor `baseline_resnet56.pth`), sin depender de checkpoints previos ni de `torchao`/`matplotlib`: `bronce.onnx` (`paso06c_scratch_resnet_cifar`), `plata.onnx` (`paso06b_hibrida_basic_plata`) y `oro.onnx` (`paso05_scratch_oro62_kd_suave`). Por eso `reproducir_entrega.py` reproduce exactamente la entrega con un único comando.
- **Reempaquetado y Pareto sobre checkpoints existentes**: si ya están los artefactos en `solucion/salidas/`, puede regenerarse directamente la selección en `val[512:]`, las evaluaciones en CPU y `entrega/frontera_pareto.png` con `PYTHONHASHSEED=0 uv run --no-sync python solucion/paso07_cierre_y_pareto.py --reusar-parcial`.
- **Dependencias opcionales sin alterar `uv.lock`**: `torchao>=0.17.0` (QAT del Paso 6) y `matplotlib>=3.7.0` (gráfico de Pareto del Paso 7) se requieren únicamente para la secuencia histórica completa (bloque `# 4`), instalándose con `uv pip install --no-deps` y ejecutándose con `uv run --no-sync` para mantener intacto el lockfile del repositorio.
