# Bitácora de Desarrollo y Experimentos — TP Final CIFAR-100 (ESP32-S3)

Registro cronológico de decisiones de ingeniería, diagnósticos, resultados en validación (`val[512:]`) y hallazgos obtenidos paso a paso. Sirve como memoria técnica viva para redactar el informe final y preparar la defensa oral.

---

## Reglas de Medición Durante el Desarrollo

- **Partición de datos (`datos.py`, `SEMILLA_SPLIT = 2026`)**:
  - `train` (`45.000` imágenes): entrenamiento, *fine-tuning* y medición de importancia de activaciones para poda.
  - `val[:512]` (`512` imágenes): calibración fija de `esp-ppq` (idéntica a `evaluar.py`).
  - `val[512:]` (`4.488` imágenes): selección honesta de arquitecturas, hiperparámetros y mejor época, sin contaminar con calibración ni tocar `test`.
  - `test` (`10.000` imágenes): reservado exclusivamente para la evaluación oficial en CPU al cierre del TP.
- **Metas físicas y de calidad (`reglas.json`)**:
  - **Bronce** *(habilita competencia)*: Pesos `.espdl` ≤ `160,0 KB` (`163.840 B`) | Pico RAM ≤ `32,0 KB` (`32.768 B`) | MACs ≤ `30,00 M` | Accuracy INT8 ≥ `63,00 %`.
  - **Plata**: Pesos `.espdl` ≤ `128,0 KB` (`131.072 B`) | Pico RAM ≤ `24,0 KB` (`24.576 B`) | MACs ≤ `8,00 M` | Accuracy INT8 ≥ `62,00 %`.
  - **Oro**: Pesos `.espdl` ≤ `64,0 KB` (`65.536 B`) | Pico RAM ≤ `16,0 KB` (`16.384 B`) | MACs ≤ `2,00 M` | Accuracy INT8 ≥ `52,00 %`.
- **Reproducibilidad binaria**: Todas las ejecuciones fijan `PYTHONHASHSEED=0` para evitar variaciones de decenas de bytes en el empaquetado `.espdl` de `esp-ppq`.

---

## Paso 0 — Entorno Reproducible WSL ↔ Google Colab Pro (`colab_runner.ipynb`)

- **Objetivo**: Dejar operativo un flujo ágil para editar/versionar localmente en WSL y ejecutar entrenamientos y cuantizaciones pesadas en GPU (Colab Pro), conservando artefactos en Google Drive.
- **Problema encontrado y solución**:
  - El entorno base de Google Colab utiliza Python 3.13, incompatible con `esp-ppq` (`Requires-Python <3.13`) y sin *wheels* precompilados para `onnxsim==0.4.36` ni `onnxruntime` fijados en `uv.lock` (que están resueltos para `cp311`).
  - Se resolvió ejecutando `uv sync --python 3.11 --frozen` dentro de Colab y montando enlaces simbólicos de `datasets/` y `solucion/salidas/` hacia Google Drive.
- **Verificación cruzada WSL vs. Colab (Tesla T4)**:
  - Mismo entorno exacto en ambos lados (`PyTorch 2.15.0+cu132`, `onnxsim 0.4.36`, `esp-ppq`).
  - `evaluar.py baseline_resnet56.onnx --rapido` idéntico en ambos: `859.492` parámetros, `125,75 M` MACs y `48,0 KB` de pico de activaciones en `Conv /features/features.1/c2/c2.0/Conv`.

---

## Paso 1 — Diagnóstico del Baseline y Validador en `val` (`paso01_diagnostico.py`)

- **Objetivo**: Desglosar etapa por etapa dónde consume recursos `baseline_resnet56.onnx` y establecer la línea de base honesta sobre `val[512:]` en CPU.
- **Nota sobre el grafo exportado**: Al exportar y simplificar con `onnxsim`, las capas `BatchNorm` ya quedan plegadas (*BN Folding*) dentro de los pesos y sesgos de cada convolución, dejando exactamente `58` capas con peso (`57` convoluciones + `1` capa lineal `fc`).

### Desglose por etapa de `baseline_resnet56.onnx`

| Etapa | Capas c/peso | Parámetros | % Parámetros | MACs | % MACs | Pico RAM viva |
|---|---:|---:|---:|---:|---:|---:|
| `Stem (32x32)` | 1 | 448 | 0,1 % | 0,44 M | 0,4 % | 19,0 KB |
| `Stage 1 (32x32)` | 18 | 41.760 | 4,9 % | 42,47 M | 33,8 % | **48,0 KB** |
| `Stage 2 (16x16)` | 19 | 162.400 | 18,9 % | 41,42 M | 32,9 % | 32,0 KB |
| `Stage 3 (8x8)` | 19 | **648.384** | **75,4 %** | 41,42 M | 32,9 % | 16,0 KB |
| `Clasificador (fc)` | 1 | 6.500 | 0,8 % | 0,01 M | 0,0 % | 4,1 KB |
| **TOTAL / PICO MÁX** | **58** | **859.492** | **100,0 %** | **125,75 M** | **100,0 %** | **48,0 KB** |

### Hallazgos clave del diagnóstico (justificación de los pasos siguientes)

1. **RAM dominada por la resolución inicial (`32x32`) y los atajos residuales**:
   - `Stage 1` aporta menos del `5 %` de los parámetros pero fija el pico global de **`48,0 KB`** porque en la 2.ª convolución de cada bloque residual (`c2`) coexisten en SRAM tres tensores de `32×32×16` (`16 KB` de la entrada retenida para la suma residual + `16 KB` salida `c1` + `16 KB` salida `c2`). Para entrar en Bronce (`≤ 32 KB`), un bloque residual estándar a `32×32` no puede superar **`10` canales** (`3 × 10 KB = 30 KB`).
   - Incluso el `Stem` por sí solo requiere `3 KB` (entrada RGB) + `16 KB` (salida) = **`19,0 KB`**, lo que demuestra que para **Oro (`≤ 16 KB`)** ni siquiera el `Stem` puede mantener `16` canales a `32×32`.
2. **Flash dominada por `Stage 3` (`8x8`) y por el sobrecosto de capas en `.espdl`**:
   - El **`75,4 %`** de todos los parámetros (`648.384`) está concentrado en `Stage 3`.
   - Además, mientras los parámetros puros equivalen a `839,3 KB` (a 1 B/peso), el archivo `baseline_resnet56.espdl` real ocupa **`971.760 B` (`949,0 KB`)**: hay **`112.268 B` (`109,6 KB`, ~`1,9 KB` por capa)** de metadatos del grafo y *biases* cuantizados en mayor precisión. Por lo tanto, no basta con angostar canales: es indispensable **reducir la cantidad de bloques/capas**.
3. **MACs repartidos en partes iguales (~`41–42 M` por etapa)**:
   - Al bajar la resolución a la mitad (`÷4` píxeles) y duplicar canales (`×4` filtros), el costo de cómputo queda empatado en las tres etapas; para bajar de `125,75 M` a `≤ 30 M` (Bronce) hay que recortar ancho y profundidad en toda la red.
4. **Tolerancia a PTQ y línea de base en `val[512:]`**:
   - En CPU sobre las `4.488` imágenes de `val[512:]`, el baseline obtiene **`72,91 %` float** y **`72,59 %` INT8** (caída de apenas `0,31` puntos al cuantizar con `esp-ppq`). Respecto al `71,83 %` oficial en `test`, `val[512:]` mide ~`0,76` puntos arriba, por lo que tomaremos como margen de seguridad apuntar ~`0,8–1,0` punto por encima del mínimo de cada nivel en `val[512:]`.

---

## Paso 2 — Poda Estructurada Directa + *Fine-Tuning* Simple (`paso02_pruning.py`)

- **Objetivo**: Medir el alcance de la intervención más simple sobre el baseline (`baseline_resnet56.pth`): poda estructurada de un solo golpe guiada por activaciones medias (`E[|A|]` sobre `640` imágenes de `train`) + reentrenamiento estándar (`60` épocas, `SGD` Nesterov, `OneCycleLR` con `lr=0,02`, sin Knowledge Distillation), guardando la mejor época sobre `val[512:]`.
- **Configuración recortada**: `ResNet` `(16, 32, 64) × 9` → **`(10, 22, 40) × 3`** bloques `Basic` por etapa (`22` capas con peso).
  - Bloques seleccionados por mayor activación de su rama residual `c2` (preservando transiciones `stride=2`): `Stage 1: [2, 3, 6]`, `Stage 2: [10, 11, 18]`, `Stage 3: [19, 26, 27]`.
- **Resultados obtenidos (Colab T4 para entrenamiento `318 s` + CPU para validación `esp-ppq`)**:
  - **Cotas físicas (todas cumplen Bronce)**:
    - Pesos `.espdl`: **`154,2 KB` (`157.888 B` ≤ `160,0 KB`)**. El sobrecosto de metadatos + *biases* bajó de `109,6 KB` (`58` capas) a **`41,8 KB`** (`22` capas), confirmando la regla empírica de **~`1,9 KB` fijos por capa con peso** en ESP-DL.
    - Pico de activaciones: **`30,0 KB` (`30.720 B` ≤ `32,0 KB`)**, clavado en `3 × 10 KB` de `Stage 1`.
    - Operaciones: **`17,12 M` MACs (`≤ 30,00 M`)**.
    - Score estimado: **`0,1493`** (reducción del `85,1 %` respecto del `1,0000` del baseline).
  - **Evolución de la calidad en `val[512:]`**:
    - Recién podado (sin *fine-tuning*): cae de `72,88 %` a **`0,80 %`** (equivalente a azar en 100 clases) por el shock de eliminar de golpe el `86,6 %` de los parámetros y `18` de los `27` bloques residuales.
    - Tras `60` épocas de *fine-tuning* simple (mejor época: `54`): recupera hasta **`61,48 %` float** y **`61,21 %` INT8** (caída float→INT8 de apenas **`0,27` puntos**).
- **Diagnóstico y decisión para el Paso 3**:
  - Aunque sobran MACs (`17,12 M / 30 M`), **casi no queda margen físico para agrandar esta ResNet**: subir `C1` de `10` a `11` llevaría la RAM a `33,0 KB > 32,0 KB`, y en Flash quedan apenas **`5,8 KB`** libres (`154,2 KB / 160,0 KB`).
  - Sin embargo, la red quedó a sólo **`1,79` puntos** del mínimo de Bronce (`61,21 %` vs `63,00 %`) y la curva seguía subiendo hasta que `OneCycleLR` apagó el *learning rate* en las últimas épocas (`55,6 %` ep 25 → `60,3 %` ep 50 → `61,5 %` ep 54).
  - **Conclusión**: No se descarta la arquitectura `(10, 22, 40) × 3` (ni el artefacto `paso02_poda_directa.onnx`, que queda como hito de comparación). En el **Paso 3** se buscará recuperar los ~`2,5–3` puntos faltantes **con costo cero de bytes y MACs** reemplazando el recorte brusco por **poda iterativa gradual + Knowledge Distillation (`KD`)** desde el baseline, y luego se explorará un escalón adicional hacia las cotas físicas de Plata (`(8, 16, 32) × 2`).

---

## Paso 3 — Poda Iterativa + Knowledge Distillation y Techo Físico de ResNet (`paso03_poda_iterativa_kd.py`)

- **Objetivo**: (1) Verificar cuánto mejora exactamente la misma arquitectura `(10, 22, 40) × 3` del Paso 2 al llegar mediante **poda estructurada iterativa + Knowledge Distillation (`KD`)** desde `baseline_resnet56.pth` (`T = 4,0`); y (2) medir empíricamente si la familia `ResNet` clásica (`Basic` `3×3`) puede alcanzar el nivel **Plata** llevándola a sus cotas físicas exactas `(8, 16, 32) × 2`.
- **Cadena de tres escalones ejecutada en Colab T4 + validación `esp-ppq` en CPU**:
  1. **Escalón 1 — Puente intermedio (`paso03_intermedio`, `(13, 28, 50) × 5`)**:
     - `305.306` parámetros, `46,98 M` MACs, `39,0 KB` de RAM; bloques elegidos `[[1, 2, 3, 5, 6], [10, 11, 15, 17, 18], [19, 24, 25, 26, 27]]`.
     - Recién podado cae a `2,63 %`, pero en `35` épocas con KD (`lr=0,02`, `alpha=0,7`, `T=4,0`, `476 s`) recupera hasta **`70,23 %` float** en `val[512:]` (época `34`), sirviendo como base sana para el siguiente corte.
  2. **Escalón 2 — Configuración Bronce (`paso03_resnet_bronce`, `(10, 22, 40) × 3`, `22` capas)**:
     - **Misma arquitectura exacta que el Paso 2**: `115.054` parámetros, `154,8 KB` (`158.560 B`) en `.espdl` (overhead `42,5 KB`), `30,0 KB` de RAM y `17,12 M` MACs (`score = 0,1497`).
     - Tras `80` épocas con KD (`lr=0,03`, `alpha=0,7`, `T=4,0`, `712 s`), la accuracy float sube de `61,48 %` (Paso 2) a **`64,17 %` (`+2,69` pts)** y la accuracy INT8 en CPU sube de `61,21 %` a **`63,19 %` (`+1,98` pts)**, cumpliendo **toda la fila de Bronce en `val[512:]`**.
     - *Nota de cautela estadística*: el margen sobre el corte de `63,00 %` en `val[512:]` es ajustado (`+0,19` pts, menor al ~`0,76` pts de diferencia observada entre `val[512:]` y `test` en el baseline, y con una caída float→INT8 de `0,98` pts). Conviene que el modelo del Paso 4 supere también el `63 %` con holgura para blindar Bronce en `test` y bajar aún más el `score`.
  3. **Escalón 3 — Límite físico de ResNet en Plata (`paso03_resnet_plata`, `(8, 16, 32) × 2`, `16` capas)**:
     - Cumple todas las cotas físicas de Plata: `47.060` parámetros, **`75,7 KB` (`77.472 B` ≤ `128 KB`)** en `.espdl` (overhead `29,7 KB` ≈ `1,86 KB/capa`), **`24,0 KB` exactos (`24.576 B` ≤ `24 KB`)** de RAM y **`6,78 M` MACs (`≤ 8,0 M`)**, con `score = 0,0668`.
     - Sin embargo, tras `80` épocas con KD (`alpha=0,5`, `T=4,0`, `557 s`), toca techo en **`56,08 %` float** y **`55,30 %` INT8** (`6,70` puntos por debajo del `62,00 %` exigido por Plata).

### Cierre de la exploración sobre modelos existentes (por qué cambiar de arquitectura en el Paso 4)

- **Techo de capacidad de convoluciones `3×3` estándar con atajo a `32×32`**:
  - En **Plata**, la restricción `3 × C1 ≤ 24 KB` obliga a `C1 ≤ 8` canales en `32×32` y a `(8, 16, 32) × 2` para no exceder `8 M` MACs, dejando muy pocos filtros para separar 100 clases (`55,30 %` vs `62 %`).
  - En **Oro** (`≤ 16 KB` RAM, `≤ 2 M` MACs), `3 × C1 ≤ 16 KB` forzaría `C1 ≤ 5` canales a `32×32` (y un `Stem` estándar de `16` canales ya consume `19 KB` por sí solo), estrangulando la entrada.
- **Descarte razonado de otras técnicas post-entrenamiento del curso sobre ResNet**:
  - *BatchNorm Folding* (`ejemplos/optimization/script01.py`): ya se aplica al 100 % al exportar/simplificar.
  - *SVD en capa densa* (`ejemplos/factorization/script01.py`): `fc` (`40 → 100`) pesa sólo ~`4 KB`; dividirla en dos capas suma ~`1,9 KB` de metadatos en `.espdl` por un ahorro casi nulo.
  - *Tucker-2 en convoluciones* (`ejemplos/factorization/script02.py`): descompone cada `Conv 3×3` en **3 convoluciones** (`1×1 → 3×3 → 1×1`), triplicando la cantidad de capas (~`+40` capas → **`+75 KB` sólo de metadatos en `.espdl`**) y sin eliminar el atajo residual de `32×32` en RAM. Como muestra el propio `script02.py`, diseñar de entrada con bloques *Depthwise Separable* (`"dws"`) e *Inverted Residual* (`"ir"`) domina en parámetros, MACs y cantidad de capas.
  - *QAT / ReLU6* (`script04b-quantize-torchao.py`): sólo puede recuperar parte de la brecha float→INT8 (`0,98` pts en Bronce, `0,78` pts en Plata), pero nunca superar el techo float (`56,08 %` en Plata); se reserva para el Paso 6 condicional sobre los ganadores finales.

---

## Resumen Acumulado de Experimentos (`val[512:]`, 4.488 imágenes)

| Paso / Etiqueta | Capas | Parámetros | Pesos `.espdl` | Pico RAM | MACs | Acc Float (`val`) | Acc INT8 (`val`) | Caída INT8 | Niveles (`val`) | Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `baseline_resnet56` (Paso 1, CPU) | 58 | 859.492 | 949,0 KB (`971.760 B`) | 48,0 KB | 125,75 M | 72,91 % | 72,59 % | +0,31 pts | ninguno | 1,0000 |
| `paso02_poda_directa` (Paso 2, CPU) | 22 | 115.054 | 154,2 KB (`157.888 B`) | 30,0 KB | 17,12 M | 61,48 % | 61,21 % | +0,27 pts | ninguno *(a 1,79 pts de Bronce)* | 0,1493 |
| `paso03_resnet_bronce` (Paso 3, CPU) | 22 | 115.054 | 154,8 KB (`158.560 B`) | 30,0 KB | 17,12 M | 64,17 % | **63,19 %** | +0,98 pts | **Bronce** *(margen +0,19 pts)* | 0,1497 |
| `paso03_resnet_plata` (Paso 3, CPU) | 16 | 47.060 | 75,7 KB (`77.472 B`) | 24,0 KB | 6,78 M | 56,08 % | 55,30 % | +0,78 pts | ninguno *(a 6,70 pts de Plata)* | 0,0668 |
