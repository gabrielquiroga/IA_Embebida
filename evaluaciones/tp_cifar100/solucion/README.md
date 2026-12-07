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

## 2. Frontera de Pareto y Análisis de Compromisos (`test`, CPU)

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

## 3. Evolución Cronológica de Ingeniería (Pasos 1 a 7)

El detalle completo de hipótesis, tablas en `val[512:]` y métricas por corrida está documentado en [`BITACORA.md`](BITACORA.md). En síntesis, la estrategia atravesó siete etapas:

1. **Paso 1 — Diagnóstico físico y de cuantización (`paso01_diagnostico.py`)**:
   - Se midió la sensibilidad por capa del `ResNet-56` base y el mapa real de `.espdl`, MACs y RAM viva.
   - Conclusión clave: los bloques tempranos (`32x32` y `16x16`) dominan el pico de activaciones (`48,0 KB` en baseline) y los últimos stages concentran la mayor parte del tamaño en `.espdl`. Además, `esp-ppq` (`target="esp32s3"`) cuantiza per-tensor con escalas potencia de 2 tras doblar `BatchNorm`.
2. **Pasos 2 y 3 — Poda estructurada y destilación sobre `ResNet` (`paso02_pruning.py`, `paso03_poda_iterativa_kd.py`)**:
   - **Qué funcionó**: la poda estructurada de canales por importancia + Knowledge Distillation (KD) redujo `ResNet-56` a ~`154 KB` `.espdl` y `17,12 M` MACs conservando `62,86 %` INT8 en `test` (`paso03_resnet_bronce`).
   - **Por qué no alcanzó al principio**: en Bronce quedó a `-0,14 pts` de `63 %` y al comprimir un `ResNet` `Basic` hasta límites Plata/Oro (`paso03_resnet_plata`), los bloques residuales estándar colapsaron en accuracy (`54,40 %` INT8) sin bajar lo suficiente en MACs (`6,78 M`).
3. **Paso 4 — Cambio a arquitecturas `DWS` y Micro-NAS guiado en INT8 (`paso04_arquitectura_plata.py`)**:
   - **Qué funcionó**: reemplazar convoluciones `3x3` densas por bloques `DWS` (Depthwise Separable) rompió la barrera de MACs y Flash (de `17,12 M` a `3,02 M` MACs y `109,8 KB` `.espdl`), alcanzando `61,99 %` INT8 en `test` con KD desde `ResNet-56` (`paso04_iter2_plata_kd_r56`, a `0,01 pts` de Plata).
   - **Límite hallado**: los bloques depthwise mostraron mayor caída `Float -> INT8` bajo escalas per-tensor potencia de 2 (`-1,75 pts` entre `63,74 %` float y `61,99 %` INT8).
4. **Paso 5 — Diseño para Oro y *Capacity Gap* (`paso05_arquitectura_oro.py`)**:
   - **Qué funcionó**: al bajar la red `DWS` a anchos `0.62x` (`40.218` params, `59,7 KB` `.espdl`, `13,5 KB` RAM, `1,33 M` MACs), entrenar con **KD suave** (`paso05_scratch_oro62_kd_suave`) logró **`57,10 %` INT8 en `test`** (`+5,10 pts` sobre el umbral `52,00 %`). Con poda extrema (`0.55x`, `paso05_poda_oro55_extremo`) se alcanzó el extremo izquierdo de Pareto (`Score = 0,0315`, `53,60 %` INT8).
   - **Qué falló**: destilar directamente con peso fuerte desde `ResNet-56` (un maestro ~21x más grande) perjudicó al alumno diminuto (*capacity gap*), resolviéndose con temperatura/peso de KD suave.
5. **Paso 6 — Mitigación INT8: `ReLU6`, `torchao` QAT y `InvRes` (`paso06_mitigacion_int8.py`)**:
   - **Hallazgo físico en `.espdl`**: `Conv + ReLU` se fusiona dentro de `.espdl`, pero `ReLU6` (`Clip(0, 6)`) no se absorbe igual y suma **`+16,1` a `+16,2 KB`** constantes al binario (llevando `oro_0.62x` de `59,7 KB` a `75,9 KB`, fuera de Oro).
   - **Hallazgo QAT (`torchao` vs `esp-ppq`)**: precondicionar con `torchao` (`X86InductorQuantizer`, escalas *per-channel* flotantes) ayudó en `plata_1.00x` (`paso06_plata_qat`: `62,81 %` INT8 en `test`, ★ Pareto), pero no transfirió de forma uniforme a `oro` ni a redes híbridas porque `esp-ppq` para `esp32s3` cuantiza *per-tensor* en potencia de 2; además `InvRes` mostró mayor sensibilidad en `esp-ppq`.
6. **Pasos 6b y 6c — Arquitectura Híbrida para Plata y Retorno a `ResNet Basic` para Bronce**:
   - **Paso 6b (`paso06b_refuerzo_hibrido.py`)**: combinar etapas tempranas/críticas con bloques `Basic` y el resto `DWS` (`paso06b_hibrida_basic_plata`, `119,2 KB`, `20,0 KB` RAM, `6,38 M` MACs) elevó la estabilidad en `val[512:]` a `62,88 %` INT8 (`62,18 %` oficial en `test`), asegurando **Plata**.
   - **Paso 6c (`paso06c_resnet_bronce.py`)**: dado que Bronce permite hasta `160 KB` `.espdl`, `32 KB` RAM y `30 M` MACs, volver a un `ResNet 100% Basic` de 22 capas entrenado desde cero (o podado gradualmente con ajuste fino y KD suave) superó el techo de las arquitecturas `DWS` en `63 %`: `paso06c_scratch_resnet_cifar` cerró en **`65,06 %` `val`** y **`64,27 %` INT8 en `test`**, mientras `paso06c_scratch_resnet_s2` marcó **`64,63 %` INT8 en `test`** (`Score = 0,1344`, ★ Pareto).
7. **Paso 7 — Cierre sin fuga y Frontera de Pareto (`paso07_cierre_y_pareto.py`)**:
   - Automatizó la selección única sobre `val[512:]`, la exportación/verificación en CPU de `bronce.onnx`, `plata.onnx`, `oro.onnx` y 22 hitos históricos, y generó `entrega/resumen_test_oficial.json` y `entrega/frontera_pareto.png`.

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
