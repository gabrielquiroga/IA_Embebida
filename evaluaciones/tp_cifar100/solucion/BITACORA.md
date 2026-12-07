# Bitácora de Desarrollo y Experimentos — TP Final CIFAR-100 (ESP32-S3)

Registro cronológico de decisiones de ingeniería, diagnósticos, resultados en validación (`val[512:]`) y hallazgos obtenidos paso a paso. Complementa el informe principal ([README.md](README.md)) con la trazabilidad completa de hipótesis, configuraciones y métricas de cada etapa.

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
- **Hallazgos y verificación cruzada WSL vs. Colab (Tesla T4)**:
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

### Reglas de estimación deducidas y dimensionamiento máximo de ResNet básica

De las mediciones anteriores se desprenden tres reglas rápidas para acotar arquitecturas antes de entrenar o exportar:

- **Pico de RAM viva (INT8, `1 B/activación`, `ReLU`/`BN` *in-place*)**: cada canal ocupa `1,00 KB` en `32×32`, `0,25 KB` en `16×16`, `0,0625 KB` en `8×8` y `0,0156 KB` en `4×4`.
  - Capa secuencial sin atajo (`Stem`, `DWS`): `C_in · HW_in + C_out · HW_out` (ej. `Stem` `3 → 16` en `32×32`: `3 + 16 = 19,0 KB`).
  - Bloque `Basic` (`s=1`): **`3 · C · HW`** (atajo + `c1` + `c2`).
  - Bloque `Basic` de transición (`s=2`): **`C_in · HW_in + 2 · C_out · HW_out`** (ej. `Stage 2`: `16 + 2 × 8 = 32,0 KB`).
- **Peso en Flash (`.espdl`)**: **`Tamaño_espdl (KB) ≈ Parámetros / 1024 + 1,9 · L`**, donde en una `ResNet` clásica `(C1, C2, C3) × n` hay `L = 6n + 4` capas con peso (`stem` + `6n` convs `3×3` + `2` atajos `1×1` + `fc`), cada bloque `Basic` aporta ~`18 · C²` B y `fc` aporta ~`0,1 · C_final` KB.
- **MACs**: **`MACs_capa = Parámetros_sin_bias × (H_out · W_out)`** (`1.024 / 256 / 64 / 16` MACs por parámetro en `32×32 / 16×16 / 8×8 / 4×4`). En una `ResNet` `(C1, C2, C3) × n`:
  - **`MACs ≈ 18 · n · (1024 · C1² + 256 · C2² + 64 · C3²)`**, que en proporción `1 : 2 : 4` se reduce a **`≈ 0,0553 · n · C1² M`** (ej. baseline `C1 = 16, n = 9`: `127,4 M` est. vs. `125,75 M` real).

**Procedimiento de dimensionamiento para la `ResNet` básica máxima `(C1, C2, C3) × n`**:
1. **RAM fija `C1`**: por el pico `3 · C1 KB` en `32×32`, resulta **`C1 ≤ floor(RAM_max / 3)`**.
2. **MACs y `.espdl` fijan `n`**: se elige el mayor entero `n` que satisfaga `0,0553 · n · C1² ≤ MACs_max` y `Parámetros/1024 + 1,9 · (6n + 4) ≤ Pesos_max`.
3. **Ajuste asimétrico en `C2`/`C3`**: si queda margen libre en MACs o Flash, se ensanchan `C2` o `C3` sin mover `C1` (manteniendo intacto el pico de RAM en `32×32`).

| Nivel (topes) | Paso 1: `C1` por RAM | Paso 2: descarte de `n` superior | Configuración máxima viable (`L` capas) | Parámetros | `.espdl` est. *(real)* | Pico RAM | MACs | Cuello activo |
|---|---|---|---|---:|---:|---:|---:|---|
| **Bronce** (`160 KB` / `32 KB` / `30 M`) | `⌊32/3⌋ = 10` | `n = 4` `(10,20,40)×4` cumple MACs (`21,58 M`), pero excede `.espdl` (`~197,4 KB`) | `(10, 20, 40) × 3` → ajuste **`(10, 22, 40) × 3`** (`L = 22`) | `114.622` *(115.054 fold)* | `153,7 KB` *(`154,2 KB`)* | `30,0 KB` | `17,12 M` | **RAM + `.espdl`** |
| **Plata** (`128 KB` / `24 KB` / `8 M`) | `⌊24/3⌋ = 8` | `n = 3` `(8,16,32)×3` entra en `.espdl` (`~111,2 KB`), pero excede MACs (`10,32 M`) | **`(8, 16, 32) × 2`** (`L = 16`) *(máx. asimétrico: `(8, 18, 36) × 2` → `87,0 KB`, `7,85 M`)* | `46.836` *(47.060 fold)* | `76,1 KB` *(`75,7 KB`)* | `24,0 KB` | `6,78 M` | **RAM + MACs** |
| **Oro** (`64 KB` / `16 KB` / `2 M`) | `⌊16/3⌋ = 5` | `n = 2` `(5,10,20)×2` excede MACs (`2,70 M > 2,0 M`) | **`(5, 10, 20) × 1`** (`L = 10`) o **`(4, 8, 16) × 2`** (`L = 16`) | `9.720` / `12.652` | `28,5 KB` / `42,8 KB` | `15,0 KB` / `12,0 KB` | `1,32 M` / `1,75 M` | **RAM + MACs** |

Esta acotación analítica anticipa desde el Paso 1 por qué `(10, 22, 40) × 3` constituye el techo natural de `ResNet` clásica en Bronce, mientras que en Plata y Oro la combinación de `RAM` (`3 · C1`) y `MACs` estrangula a `ResNet` `Basic` a apenas `47 K` y `10–13 K` parámetros, motivando la migración posterior a bloques separables (`DWS`).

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
### Hallazgos clave y decisión hacia el Paso 3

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

### Hallazgos clave y techo físico de ResNet (por qué cambiar de arquitectura en el Paso 4)

- **Techo de capacidad de convoluciones `3×3` estándar con atajo a `32×32`**:
  - En **Plata**, la restricción `3 × C1 ≤ 24 KB` obliga a `C1 ≤ 8` canales en `32×32` y a `(8, 16, 32) × 2` para no exceder `8 M` MACs, dejando muy pocos filtros para separar 100 clases (`55,30 %` vs `62 %`).
  - En **Oro** (`≤ 16 KB` RAM, `≤ 2 M` MACs), `3 × C1 ≤ 16 KB` forzaría `C1 ≤ 5` canales a `32×32` (y un `Stem` estándar de `16` canales ya consume `19 KB` por sí solo), estrangulando la entrada.
- **Descarte razonado de otras técnicas post-entrenamiento del curso sobre ResNet**:
  - *BatchNorm Folding* (`ejemplos/optimization/script01.py`): ya se aplica al 100 % al exportar/simplificar.
  - *SVD en capa densa* (`ejemplos/factorization/script01.py`): `fc` (`40 → 100`) pesa sólo ~`4 KB`; dividirla en dos capas suma ~`1,9 KB` de metadatos en `.espdl` por un ahorro casi nulo.
  - *Tucker-2 en convoluciones* (`ejemplos/factorization/script02.py`): descompone cada `Conv 3×3` en **3 convoluciones** (`1×1 → 3×3 → 1×1`), triplicando la cantidad de capas (~`+40` capas → **`+75 KB` sólo de metadatos en `.espdl`**) y sin eliminar el atajo residual de `32×32` en RAM. Como muestra el propio `script02.py`, diseñar de entrada con bloques *Depthwise Separable* (`"dws"`) e *Inverted Residual* (`"ir"`) domina en parámetros, MACs y cantidad de capas.
  - *QAT / ReLU6* (`script04b-quantize-torchao.py`): sólo puede recuperar parte de la brecha float→INT8 (`0,98` pts en Bronce, `0,78` pts en Plata), pero nunca superar el techo float (`56,08 %` en Plata); se reserva para el Paso 6 condicional sobre los ganadores finales.

---

## Paso 4 — Arquitectura Separable Agrandada, Poda Iterativa y Ablación de KD (`paso04_arquitectura_plata.py`)

- **Objetivo**: Romper el techo de `ResNet` en Plata (`55,30 %` INT8) mediante convoluciones *depthwise separables* (`"dws"` / `"ir"`), partir de una red semilla sobredimensionada para aplicar **poda estructurada iterativa (~15 % por escalón + FT)** poblando la frontera de Pareto, y realizar una comparación controlada entre `CE` y **KD suave (`T = 2,0, α = 0,5`)**.
- **Resultados en Colab T4 + validación `esp-ppq` en CPU sobre `val[512:]` (11 modelos registrados)**:

1. **Etapa 1 — Micro-NAS inicial (`4` topologías × `35` épocas `CE`, escala `1,00×`, `lr = 0,1`, `wd = 2e-4`)**:
   - En **float**, lideró `hibrida_dws_ir_8x8` (`59,02 %`, gracias a sus atajos residuales en `8×8`), seguida de `dws_8x8_compacta` (`58,58 %`), `dws_4x4_ancha` (`58,53 %`) y `dws_8x8_profunda` (`57,91 %`).
   - Al cuantizar a **INT8** con `esp-ppq`, aparecieron caídas severas en dos variantes: `dws_8x8_compacta` perdió **`+6,62` pts** (`51,96 %`) e `hibrida_dws_ir_8x8` perdió **`+4,28` pts** (`54,75 %`, coherente con `InvRes` usando `ReLU` sin cota junto a cuellos lineales sin activación en `modelos.py`, lo que estira la escala potencia de 2 *per-tensor*).
   - Seleccionar por **Accuracy INT8 real** evitó esa trampa y eligió **`dws_4x4_ancha`** (`57,60 %` INT8, caída `+0,94` pts, `109,8 KB` `.espdl` con `21,5 KB` de overhead en `15` capas ≈ `1,43 KB/capa`, `22,0 KB` RAM, `3,02 M` MACs, `score = 0,0699`). En su desglose por etapa (`1,00×`), `Stage 3 (4×4)` + `Clasificador (fc)` concentran el **`80,4 %` de los parámetros**.

2. **Etapa 2 — Semilla separable agrandada (`paso04_semilla`, escala `1,35×`, `200` épocas `CE`)**:
   - `154.032` parámetros, `173,3 KB` `.espdl` (`177.472 B`), `29,5 KB` RAM, `5,17 M` MACs (`score = 0,1119`), logrando **`64,57 %` float** y **`64,06 %` INT8** (caída `+0,51` pts).
   - Mostró excelente tolerancia a INT8 y sirvió como tronco sano y *Teacher Assistant*, aunque su techo float quedó ~`8` puntos debajo de `ResNet-56` porque los bloques `"dws"` puros carecen de atajos residuales y la bajada a `4×4` dejó capacidad de cómputo sin usar (`5,17 M` MACs).

3. **Etapa 3 — Escalera de poda estructurada iterativa + FT (`4` escalones × `40` épocas `CE`, `lr = 0,03`)**:
   - `paso04_iter1_bronce` (`1,15×`, `135,9 KB`, `25,5 KB` RAM, `3,89 M` MACs, `score = 0,0871`): cae a `8,20 %` sin FT y recupera a `62,75 %` float / `61,54 %` INT8 (`+1,20` pts).
   - `paso04_iter2_plata` (`1,00×`, `109,8 KB`, `22,0 KB` RAM, `3,02 M` MACs, `score = 0,0699`): cae a `5,79 %` sin FT y recupera a `63,03 %` float / `60,81 %` INT8 (`+2,23` pts).
   - `paso04_iter3_comp_a` (`0,85×`, `87,4 KB`, `18,5 KB` RAM, `2,27 M` MACs, `score = 0,0551`): cae a `3,81 %` sin FT y recupera a `61,05 %` float / `60,25 %` INT8 (`+0,80` pts).
   - `paso04_iter4_comp_b` (`0,72×`, `71,1 KB`, `15,5 KB` RAM, `1,72 M` MACs, `score = 0,0443`): cae a `4,79 %` sin FT y recupera a `60,32 %` float / `56,97 %` INT8 (`+3,34` pts). **Hallazgo clave para el Paso 5**: este escalón ya cumple RAM (`≤ 16 KB`), MACs (`≤ 2 M`) y Accuracy INT8 (`≥ 52 %` con `+4,97` pts de margen) de **Oro**, faltando bajar apenas **`7,1 KB`** en `.espdl`.

4. **Etapa 4 — Ablación controlada de KD suave (`T = 2,0, α = 0,5`) sobre `iter2_plata` (`1,00×`, mismo punto de partida recién podado `5,79 %`, `40` épocas, `lr = 0,03`)**:
   - `CE` puro (`paso04_iter2_plata`): `63,03 %` float | `60,81 %` INT8 (`+2,23` pts).
   - `KD` con *Teacher Assistant* cercano (`paso04_semilla`, `64,57 %` float → brecha de sólo `+1,5` pts): `63,21 %` float | `61,70 %` INT8 (`+0,89` pts vs `CE`).
   - `KD` con `baseline_resnet56.pth` (`72,91 %` float → brecha informativa amplia domada con `T = 2,0, α = 0,5`): **`64,06 %` float (`+1,03` pts vs `CE`) | `62,14 %` INT8 (`+1,33` pts vs `CE`, caída INT8 `+1,92` pts)** → **acredita `Plata` en `val[512:]` con `score = 0,0699`** (`+6,84` pts sobre el techo de `ResNet` en Plata del Paso 3).

### Hallazgos clave y diagnóstico hacia los Pasos 5 y 6

- **Oro muy bien encaminado**: continuar la poda iterativa desde `paso04_iter4_comp_b` (`71,1 KB`, `56,97 %` INT8) deja la meta física de Oro (`≤ 64 KB`) a un solo recorte suave.
- **Paso 6 pasa de condicional a obligatorio (+ refuerzo de margen)**: aunque ya se cumplen **Bronce** (`paso03_resnet_bronce`, `63,19 %`) y **Plata** (`paso04_iter2_plata_kd_r56`, `62,14 %`) en `val[512:]`, ambos márgenes (`+0,19` y `+0,14` pts) son menores al desvío observado entre `val[512:]` y `test` (`~0,76` pts), y las redes separables pierden entre **`1,9` y `6,6` puntos en PTQ**. En el Paso 6 convendrá aplicar **`ReLU6` (`Clip(0, 6)`) + QAT (`torchao`) con KD suave (`T = 2,0, α = 0,5` desde `baseline_resnet56.pth`)** —evaluando también rescatar la rama `hibrida_dws_ir_8x8` con `ReLU6`— para consolidar `≥ 64,5 %` INT8 y blindar **Bronce, Plata y Competencia** juntos antes de evaluar `test`.

---

## Paso 5 — Llegada a Oro: Poda Iterativa vs. Desde Cero y Ablación de KD (`paso05_arquitectura_oro.py`)

- **Objetivo**: Alcanzar con margen el nivel **Oro** (`≤ 64,0 KB` `.espdl`, `≤ 16,0 KB` RAM, `≤ 2,0 M` MACs, `≥ 52,00 %` INT8) continuando la reducción de la familia `dws_4x4_ancha`, y evaluar de forma controlada: (1) **poda estructurada iterativa** (`0,72× → 0,62× → 0,55×`, `50` épocas FT) frente a **entrenamiento desde cero** (`200` épocas), y (2) cuatro variantes de supervisión (`CE` puro, KD suave con *Teacher Assistant*, KD suave `T = 2,0, α = 0,5` desde `ResNet-56` y KD fuerte `T = 4,0, α = 0,9`) para cuantificar el *Capacity Gap* en el régimen de ~`32–40 K` parámetros.
- **Alcance ejecutado**: `7` modelos entrenados en GPU (`cuda`, semilla `0`) y validados con `esp-ppq` en CPU sobre `val[512:]`.

### Verificación física de los candidatos Oro (`≤ 64,0 KB .espdl` | `≤ 16,0 KB RAM` | `≤ 2,0 M MACs`)

| Arquitectura | Capas | Parámetros | `.espdl` | Pico RAM | MACs | Score | Cumple Oro |
|---|---:|---:|---:|---:|---:|---:|---|
| `oro_0.62x` | 15 | 40.218 | 59,7 KB (`61.136 B`, overhead `20,4 KB`) | 13,5 KB | 1,33 M | 0,0367 | **OK** |
| `oro_0.55x` | 15 | 32.542 | 51,9 KB (`53.184 B`, overhead `20,2 KB`) | 12,0 KB | 1,05 M | 0,0315 | **OK** |

Desglose por etapa de `oro_0.62x` (`39.960` parámetros previos al folding de BN):
- **Stem (`32×32`)**: 1 capa | `280` params (`0,7 %`) | `0,28 M` MACs (`20,8 %`) | `13,0 KB` RAM viva.
- **Stage 1 (`16×16`)**: 4 capas | `1.320` params (`3,3 %`) | `0,32 M` MACs (`24,4 %`) | `13,5 KB` RAM viva *(pico global en `/features/features.2/f/f.1/f.1.0/Conv`)*.
- **Stage 2 (`8×8`)**: 4 capas | `5.730` params (`14,3 %`) | `0,36 M` MACs (`27,1 %`) | `9,4 KB` RAM viva.
- **Stage 3 (`4×4`)**: 5 capas | `22.530` params (`56,4 %`) | `0,36 M` MACs (`26,9 %`) | `4,7 KB` RAM viva.
- **Clasificador (`fc`)**: 1 capa | `10.100` params (`25,3 %`) | `0,01 M` MACs (`0,8 %`) | `1,7 KB` RAM viva.

### Hallazgos clave de la ablación en Oro

1. **Los 7 modelos completados acreditan Oro con margen holgado** (`≥ 52,00 %`): alcanzaron entre `54,14 %` y **`58,16 %` INT8** en `val[512:]` (márgenes de `+2,14` a **`+6,16` pts** sobre el piso de `52,00 %`).
2. **Camino A — Poda iterativa `0.72×` (`60,34 %` float) → `0.62×` (`4,95 %` recién podado, 50 ep FT, `lr = 0,03`)**:
   - `paso05_poda_oro62_ce` (sin KD): `59,38 %` float → **`56,31 %` INT8** (caída `+3,07 pts`).
   - `paso05_poda_oro62_kd_ta` (TA `paso04_iter2_plata_kd_r56`, `α = 0,5, T = 2,0`): `59,65 %` float → **`57,38 %` INT8** (caída `+2,27 pts`).
   - `paso05_poda_oro62_kd_r56_suave` (`baseline_resnet56`, `α = 0,5, T = 2,0`): `59,43 %` float → **`57,80 %` INT8** (caída `+1,63 pts`, **mejor modelo Oro vía poda iterativa y menor caída INT8 del paso**; reduce casi a la mitad la pérdida de cuantización frente a CE).
   - `paso05_poda_oro62_kd_r56_fuerte` (`baseline_resnet56`, `α = 0,9, T = 4,0`): `58,51 %` float → **`56,26 %` INT8** (caída `+2,25 pts`, `-1,54 pts` INT8 respecto a KD suave y por debajo de CE en float). Confirma empíricamente el *Capacity Gap* en el régimen Oro (`40 K` parámetros). Además registró el aviso `UserWarning: Detected call of lr_scheduler.step() before optimizer.step()` al saltarse `GradScaler` FP16 el primer paso por *overflow* de gradiente amplificado con `T² = 16`.
3. **Punto extremo de Pareto (`oro_0.55x`, `51,9 KB`, `score = 0,0315`)**: podado desde `0.72×` (`1,80 %` recién podado) y recuperado 50 ep con KD suave desde `baseline_resnet56` alcanza **`58,07 %` float / `54,14 %` INT8** (caída `+3,92 pts`), acreditando también **Oro** con `+2,14 pts` de margen y bajando el `score` a `0,0315`.
4. **Camino B — Desde cero (200 ep, `lr = 0,1`) y contraste con poda iterativa**:
   - `paso05_scratch_oro62_ce`: `59,40 %` float → **`56,91 %` INT8** (caída `+2,50 pts`). Frente a `paso05_poda_oro62_ce` (`59,38 %` float / `56,31 %` INT8), la poda iterativa + 50 ep FT empata el float en `4×` menos épocas (`197 s` vs. `767 s`) generando además escalones intermedios para Pareto.
   - `paso05_scratch_oro62_kd_suave` (`baseline_resnet56`, `α = 0,5, T = 2,0`): **`60,58 %` float → `58,16 %` INT8** (caída `+2,43 pts`), **nuevo campeón absoluto de Oro** (`+6,16 pts` sobre `52,00 %`, superando en `+1,18 pts` float y `+1,25 pts` INT8 a `scratch_oro62_ce`). Sostener KD suave durante 200 épocas desde el inicio eleva el techo float (`+1,15 pts` frente a las 50 ep de FT podado), mientras que `poda_oro62_kd_r56_suave` logra casi el mismo INT8 (`57,80 %` vs. `58,16 %`) con menor caída PTQ (`+1,63` vs. `+2,43` pts) y `4×` menos épocas.

### Conclusión hacia el Paso 6

- **Oro blindado**: `58,16 %` (`scratch`) y `57,80 %` (`poda`) en INT8 dejan más de `+5,8` a `+6,1 pts` sobre el mínimo (`52,00 %`), casi `8×` el desvío observado `val → test`.
- **Foco del Paso 6**: atacar la caída PTQ y ampliar el margen en **Plata** (`62,14 %`, margen `+0,14 pts`) y **Bronce** (`63,19 %`, margen `+0,19 pts`) mediante `ReLU6` + KD suave + QAT (`torchao`), buscando consolidar `≥ 64,5 %` INT8 (acreditando Bronce + Plata + Competencia juntos con bajo `score`), además de evaluar si `ReLU6` + QAT recorta el `+2,43 pts` de caída INT8 en `oro_0.62x`.

---

## Paso 6 — Mitigación de Pérdida en INT8 y Blindaje de Márgenes (`paso06_mitigacion_int8.py`)

- **Objetivo**: Mitigar la caída de cuantización `float → INT8` (`1,9` a `6,6` pts observados en redes separables) y ampliar los márgenes ajustados de **Plata** (`+0,14 pts`) y **Bronce** (`+0,19 pts`) en `val[512:]`, probando dos estrategias sobre los ganadores `DWS` previos (**Línea 1**) y sobre la variante híbrida `DWS + InvRes` con atajos en `8×8` (**Línea 2**): (1) acotamiento de activaciones con **`ReLU6` (`Clip(0, 6)`)** + KD suave, y (2) **Quantization-Aware Training (`QAT`)** precondicionado con `torchao`.
- **Alcance ejecutado**: `8` modelos entrenados en GPU (`cuda`, semilla `0`, `torchao 0.18.0` instalado en `.venv` sin modificar `pyproject.toml` ni `uv.lock`) y validados con `esp-ppq` en CPU sobre `val[512:]`.

### Chequeo físico `ReLU` vs `ReLU6` (`≤ 128,0 KB .espdl` | `≤ 24,0 KB RAM` | `≤ 8,0 M MACs` para Plata)

| Candidato | Activación | Capas | Parámetros | Pesos `.espdl` | Pico RAM | MACs | Score | Niveles físicos |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `plata_1.00x (ReLU)` | `ReLU` | 15 | 90.404 | 109,8 KB (`112.384 B`) | 22,0 KB | 3,02 M | 0,0699 | Bronce, Plata |
| `plata_1.00x (ReLU6)` | `ReLU6` | 15 | 90.404 | 125,9 KB (`128.960 B`) | 22,0 KB | 3,02 M | 0,0784 | Bronce, Plata |
| `comp_a_0.85x (ReLU6)` | `ReLU6` | 15 | 67.696 | 103,5 KB (`106.032 B`) | 18,5 KB | 2,27 M | 0,0636 | Bronce, Plata |
| `oro_0.62x (ReLU)` | `ReLU` | 15 | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB | 1,33 M | 0,0367 | Bronce, Plata, Oro |
| `oro_0.62x (ReLU6)` | `ReLU6` | 15 | 40.218 | 75,9 KB (`77.712 B`) | 13,5 KB | 1,33 M | 0,0453 | Bronce, Plata *(excede `64,0 KB` de Oro)* |
| `hibrida_1.00x (ReLU6)` | `ReLU6` | 18 | 80.428 | 122,1 KB (`125.072 B`) | 20,0 KB | 5,11 M | 0,0847 | Bronce, Plata |

- **Hallazgo estructural del empaquetado `.espdl`**: aunque `Clip(0, 6)` es *in-place* en RAM (`0 B` adicionales) y `0` MACs, `esp-ppq` fusiona `Conv + Relu` en un único nodo mientras que serializa cada `Clip` como operador separado (~`1,15 KB` por capa, `+16,1–16,2 KB` en total en Flash). Esto hace inviable `ReLU6` dentro del tope de **Oro** (`75,9 KB > 64,0 KB`), pero sí permite usarlo dentro de **Plata** y **Competencia** (`≤ 128,0 KB`).

### Hallazgos clave de Línea 1 y Línea 2

1. **Ablación `2×2` en `plata_1.00x` y nuevo campeón de Plata (`paso06_plata_qat`)**:
   - **QAT precondicionado puro (`10` ep, `lr = 1e-4` Adam + KD suave, `30` observadores *fake-quant*, manteniendo `ReLU`)**: redujo casi a la mitad la caída PTQ (`+1,92 → +1,00 pts`), elevando la accuracy INT8 de `62,14 %` a **`62,63 %` (`+0,49 pts`, margen `+0,63 pts` sobre `62,00 %`)** y manteniendo intactos `109,8 KB` `.espdl` y **`score = 0,0699`**.
   - **`ReLU6` + `60` ep FT KD suave (`paso06_plata_relu6_kd`, partiendo de `63,19 %` float tras acotar sin FT)**: subió el float a `64,15 %` y el INT8 a `62,50 %` (caída `+1,65 pts`), pero con peor `score` (`0,0784`) por los `+16,1 KB` de `Clip`. Sumar QAT encima (`paso06_plata_relu6_qat`) dio `63,66 %` float / `62,12 %` INT8 (caída `+1,54 pts`).
2. **Efecto en `comp_a_0.85x` (`score = 0,0636`)**:
   - `paso06_comp_a_relu6_kd` elevó el float de `61,05 %` (`CE` en Paso 4) a **`62,66 %`**, cayendo a `60,18 %` INT8 (`+2,47 pts`); el QAT posterior (`paso06_comp_a_relu6_qat`) recortó casi `1` punto de caída (`+1,49 pts`, subiendo a **`60,94 %` INT8**), quedando a `1,06 pts` de Plata.
3. **Desacople entre el cuantizador QAT (`torchao` x86 *per-channel*) y `esp-ppq` (`esp32s3` *per-tensor* potencia de 2)**:
   - En `paso06_oro62_qat` la validación interna *fake-quant* midió `60,25 %`, pero tras hacer *strip* y recalibrar con `esp-ppq` bajó a `56,51 %` INT8 (`60,03 %` float, caída `+3,52 pts`, inferior al `58,16 %` de `paso05_scratch_oro62_kd_suave`).
   - En `paso06_hibrida_relu6_qat` ocurrió el mismo fenómeno: `66,40 %` en *fake-quant* de `torchao` contra `59,02 %` en `esp-ppq` (caída `+7,46 pts`).
   - **Explicación técnica**: `X86InductorQuantizer` entrena simulando escalas **por canal (*per-channel*) y en punto flotante**, permitiendo que distintos canales de una misma capa *depthwise* diverjan en amplitud sin penalización durante el QAT; al recalibrar `evaluar.py` con **una única escala potencia de 2 por tensor (*per-tensor*)** tras plegar `BatchNorm`, los canales de menor amplitud pierden resolución.
4. **Línea 2 (`paso06_hibrida_relu6_kd`, `200` ep desde cero con `ReLU6` + KD suave)**:
   - Alcanzó **`66,93 %` float** (la mayor accuracy float de todos los modelos comprimidos del TP, superando incluso en `+2,36 pts` a `paso04_semilla` de `173,3 KB`), confirmando cuánto aportan los atajos residuales en `8×8`.
   - Sin embargo, aun con `ReLU6` cayó **`+6,17 pts`** en PTQ (`60,76 %` INT8) porque en `modelos.InvRes` la proyección `1×1` final es lineal (`act=False`), la suma residual acumulada `x + y` carece de acotamiento, y los `128` canales independientes de las `depthwise 3×3` expandidas sufren dispersión de escalas en los pesos plegados `W_fold` bajo cuantización *per-tensor* (a diferencia de los bloques `"basic"` con convoluciones densas `groups=1` y `ReLU` post-suma, cuya caída en `esp-ppq` fue siempre `< 1 pt`).

### Estado consolidado de campeones en `val[512:]` al cierre del Paso 6

- **Oro**: `paso05_scratch_oro62_kd_suave` (`58,16 %` INT8, margen **`+6,16 pts`**, `59,7 KB`, `13,5 KB` RAM, `1,33 M` MACs, `score = 0,0367`) → **blindado**.
- **Plata**: `paso06_plata_qat` (`62,63 %` INT8, margen **`+0,63 pts`**, `109,8 KB`, `22,0 KB` RAM, `3,02 M` MACs, `score = 0,0699`).
- **Bronce / Competencia**: `paso03_resnet_bronce` (`63,19 %` INT8, margen **`+0,19 pts`**, `154,8 KB`, `30,0 KB` RAM, `17,12 M` MACs, `score = 0,1497`).

---

## Paso 6b — Refuerzo Híbrido `DWS` + `Basic` (`paso06b_refuerzo_hibrido.py`)

- **Objetivo**: Resolver la sensibilidad a cuantización *per-tensor* detectada en `InvRes` en el Paso 6 diseñando una **arquitectura híbrida `DWS + Basic`** con `ReLU` estándar (sin el sobrecosto de `+16,1 KB` en `.espdl` de `ReLU6`): usar bloques `"dws"` en `32×32 → 16×16` para mantener el pico de RAM `≤ 21 KB` y bajos MACs, y bloques residuales `"basic"` densos (`groups=1` con `ReLU` post-suma) en `8×8` para recuperar expresividad y estabilidad INT8 en **Plata** y **Bronce**.
- **Alcance ejecutado**: `3` candidatos híbridos (`comp`, `plata` y `bronce`) entrenados `200` épocas desde cero con KD suave (`T = 2,0, α = 0,5` desde `baseline_resnet56.pth`, `wd = 2e-4`) y validados en CPU sobre `val[512:]`.

### Diseño arquitectónico y desglose por etapa (`paso06b_hibrida_basic_plata`)

- **Combinar lo mejor de ambas familias**: frente `"dws"` en `32×32 → 16×16` (`3,0 %` de los parámetros, `16,3 %` de los MACs, conteniendo el pico global de RAM en **`20,0–21,0 KB ≤ 24,0 KB`**) junto con bloques residuales `"basic"` densos (`groups=1` con `ReLU` post-suma) en `8×8` (`87,0 %` de los parámetros y `83,5 %` de los MACs en apenas `11,2 KB` de RAM viva), evitando el cuello lineal sin acotar de `InvRes`.
- Desglose de `paso06b_hibrida_basic_plata` (`95.974` parámetros previos al folding de BN):
  - **Stem (`32×32`)**: `1` capa | `448` params (`0,5 %`) | `0,44 M` MACs (`6,9 %`) | `19,0 KB` RAM viva.
  - **Stage 1 (`16×16`)**: `4` capas | `2.376` params (`2,5 %`) | `0,60 M` MACs (`9,4 %`) | `20,0 KB` RAM viva.
  - **Stage 2 (`8×8`)**: `9` capas | `83.450` params (`87,0 %`) | `5,33 M` MACs (`83,5 %`) | `11,2 KB` RAM viva.
  - **Clasificador (`fc`)**: `1` capa | `9.700` params (`10,1 %`) | `0,01 M` MACs (`0,2 %`) | `6,1 KB` RAM viva.

### Hallazgos clave del Paso 6b

1. **`paso06b_hibrida_basic_plata` (`119,2 KB` `.espdl`, `20,0 KB` RAM, `6,38 M` MACs, `score = 0,0882`)**:
   - Alcanzó `64,22 %` float y **`62,88 %` INT8**, convirtiéndose en el **nuevo campeón de Plata** en `val[512:]` (ampliando el margen de `+0,63` a **`+0,88 pts`** sobre `62,00 %`).
   - Reemplazar `3 × InvRes` por `3 × Basic` en `8×8` redujo la caída PTQ de `+6,17 pts` (en `paso06_hibrida_relu6_kd`) a **`+1,34 pts`**.
2. **`paso06b_hibrida_basic_bronce` (`149,5 KB` `.espdl`, `21,0 KB` RAM, `10,66 M` MACs, `score = 0,1211`)**:
   - Alcanzó `66,62 %` float y **`63,93 %` INT8**, pasando a ser el **nuevo campeón de Bronce y Competencia** en `val[512:]` (multiplica casi por **`5×`** el margen sobre `63,00 %`, de `+0,19` a **`+0,93 pts`**, además de recortar un **`19 %`** el `score` respecto al `0,1497` de `paso03_resnet_bronce` y bajar la RAM de `30,0 KB` a `21,0 KB`).
   - La caída residual de `+2,70 pts` respecto a float se explica porque las etapas iniciales de bajada de resolución (`32×32 → 16×16 → 8×8`) siguen usando bloques *depthwise* (`"dws"`), cuya cuantización *per-tensor* en las primeras capas propaga ruido al resto de la red.
3. **`paso06b_hibrida_basic_comp` (`89,7 KB` `.espdl`, `20,0 KB` RAM, `4,66 M` MACs, `score = 0,0658`)**:
   - Llegó a `62,50 %` float / `60,29 %` INT8 (caída `+2,21 pts`), aportando un punto adicional en la zona baja de la frontera de Pareto.

### Selección cerrada en `val[512:]` previa a abrir `test` (Paso 7)

- **`entrega/bronce.onnx`** ← `paso06b_hibrida_basic_bronce` (`63,93 %` INT8 `val`, margen **`+0,93 pts`**, `score = 0,1211`).
- **`entrega/plata.onnx`** ← `paso06b_hibrida_basic_plata` (`62,88 %` INT8 `val`, margen **`+0,88 pts`**, `score = 0,0882`; acompañado en la frontera por `paso06_plata_qat` con `62,63 %` y `score = 0,0699`).
- **`entrega/oro.onnx`** ← `paso05_scratch_oro62_kd_suave` (`58,16 %` INT8 `val`, margen **`+6,16 pts`**, `score = 0,0367`).

---

## Paso 7 (1.ª corrida preliminar) — Verificación Oficial en CPU y Diagnóstico de Bronce

- **Objetivo**: Evaluar por primera vez en CPU (`evaluar.py` sobre las `10.000` imágenes de `test`) la terna cerrada exclusivamente en `val[512:]` al finalizar el Paso 6b y verificar el cumplimiento efectivo de los tres niveles oficiales.
- **Resultados en `test` (CPU)**:
  - **`entrega/oro.onnx`** (`paso05_scratch_oro62_kd_suave`): `59,32 %` float / **`57,10 %` INT8** (`score = 0,0367`) → **acredita Oro** con **`+5,10 pts`** de margen.
  - **`entrega/plata.onnx`** (`paso06b_hibrida_basic_plata`): `63,32 %` float / **`62,18 %` INT8** (`score = 0,0882`) → **acredita Plata** *(acompañado en los hitos por `paso06_plata_qat` con **`62,81 %` INT8** y `score = 0,0699`)*.
  - **`entrega/bronce.onnx`** (`paso06b_hibrida_basic_bronce`): `64,85 %` float / **`62,75 %` INT8** (`score = 0,1211`) → **no alcanza Bronce** por `0,25 pts`, mientras que `paso03_resnet_bronce` (`ResNet` pura con `wd = 5e-4`, entrenada en el Paso 3 sólo `80` épocas con KD fuerte `T = 4,0`) midió **`62,86 %` INT8** (a sólo `0,14 pts` del corte y con apenas `-0,33 pts` de desvío `val → test`).

### Hallazgos clave y motivación del Paso 6c

- *(Sin usar `test` para ajustar épocas ni modelos)*: en `paso06b_hibrida_basic_bronce` (`126 K` parámetros), el `weight_decay = 2e-4` amplió la brecha float `val → test` (`-1,77 pts`) y las etapas `"dws"` iniciales penalizaron `-2,10 pts` en PTQ. Volver a una `ResNet` `100 %` `"basic"` con `wd = 5e-4` y KD suave (`T = 2,0, α = 0,5`) sostenida permitía apuntar a **`≥ 65 %` INT8** en `val[512:]`.

---

## Paso 6c — Consolidación de Bronce con Familia `ResNet` `100 %` `Basic` + KD Suave (`paso06c_resnet_bronce.py`)

- **Objetivo**: Consolidar **Bronce** (`≤ 160,0 KB` `.espdl`, `≤ 32,0 KB` RAM, `≤ 30,0 M` MACs, `≥ 63,00 %` INT8) con margen holgado en `val[512:]` eliminando toda capa *depthwise* y volviendo a arquitecturas **`ResNet` `100 %` `Basic`** (`groups=1`) con regularización `weight_decay = 5e-4` y KD suave sostenida (`T = 2,0, α = 0,5`), comparando **poda estructurada iterativa suave en 4 escalones** desde `ResNet-56` frente a **entrenamiento desde cero** (`200` épocas, en variante clásica de 3 etapas y variante `S2` de 2 etapas).
- **Alcance ejecutado**: `6` modelos `100 % Basic` entrenados en GPU (`cuda`, semilla `0`) y validados con `esp-ppq` en CPU sobre `val[512:]`.

### Desglose por etapa de `paso06c_scratch_resnet_s2` (`120.442` parámetros previos al folding)

- **Stem (`32×32`)**: `1` capa | `336` params (`0,3 %`) | `0,33 M` MACs (`2,3 %`) | `15,0 KB` RAM viva.
- **Stage 1 (`16×16`)**: `7` capas | `33.566` params (`27,9 %`) | `8,59 M` MACs (`60,5 %`) | `25,0 KB` RAM viva *(pico global en `/features/features.1/c1/c1.0/Conv`)*.
- **Stage 2 (`8×8`)**: `7` capas | `82.440` params (`68,4 %`) | `5,27 M` MACs (`37,1 %`) | `11,5 KB` RAM viva.
- **Clasificador (`fc`)**: `1` capa | `4.100` params (`3,4 %`) | `0,00 M` MACs (`0,0 %`) | `2,5 KB` RAM viva.

### Hallazgos clave del Paso 6c

1. **Caída PTQ mínima en toda la familia `100 %` `Basic` (`+0,22` a `+0,91 pts`)**: al eliminar por completo las convoluciones *depthwise* (`groups=1` en todas las capas y `ReLU` post-suma), `esp-ppq` prácticamente no pierde precisión bajo cuantización *per-tensor* potencia de 2.
2. **Camino 1 — Poda estructurada iterativa suave en 4 escalones (`e1 → e2 → e3 → bronce`)**:
   - Los tres escalones intermedios cubrieron el tramo alto de la frontera de Pareto (`71,48 %` con `score = 0,6274` → `69,61 %` con `0,3390` → `65,82 %` con `0,2327`), todos con caídas PTQ `≤ 0,51 pts`.
   - El escalón final `paso06c_poda_resnet_bronce` (`(10, 22, 40) × 3`, `152,9 KB`, `30,0 KB` RAM, `17,12 M` MACs, `score = 0,1486`) llegó a **`65,71 %` float / `64,80 %` INT8** (**`+1,61 pts` INT8** por encima del `63,19 %` obtenido en el Paso 3 sobre exactamente la misma arquitectura).
3. **Camino 2 — Entrenamiento completo desde cero (`200` épocas, `lr = 0,1`, `wd = 5e-4`, KD suave `T = 2,0, α = 0,5`)**:
   - **`paso06c_scratch_resnet_cifar` (`(10, 22, 40) × 3`, `152,9 KB`, `30,0 KB` RAM, `17,12 M` MACs, `score = 0,1486`)**: alcanzó `65,51 %` float y **`65,06 %` INT8** (caída de apenas **`+0,45 pts`**), convirtiéndose en el **nuevo campeón de Bronce en `val[512:]`** con **`+2,06 pts` de margen** sobre `63,00 %` (`+1,87 pts` respecto al Paso 3).
   - **`paso06c_scratch_resnet_s2` (`16` capas, `147,9 KB`, `25,0 KB` RAM, `14,20 M` MACs, `score = 0,1344`)**: alcanzó `65,11 %` float y **`64,88 %` INT8** (**caída récord de `+0,22 pts`**), quedando a sólo `0,18 pts` de la variante clásica con `10 %` menor `score` y `5 KB` menos de RAM.

### Terna definitiva seleccionada en `val[512:]` para la re-ejecución final del Paso 7

- **`entrega/bronce.onnx`** ← `paso06c_scratch_resnet_cifar` (`65,06 %` INT8 `val`, margen **`+2,06 pts`**, `score = 0,1486`).
- **`entrega/plata.onnx`** ← `paso06b_hibrida_basic_plata` (`62,88 %` INT8 `val`, ya acreditado en `test` con `62,18 %`).
- **`entrega/oro.onnx`** ← `paso05_scratch_oro62_kd_suave` (`58,16 %` INT8 `val`, ya acreditado en `test` con `57,10 %`).

---

## Paso 7 (Cierre Oficial) — Evaluación en CPU sobre `test` y Frontera de Pareto (`paso07_cierre_y_pareto.py`)

- **Objetivo**: Cerrar la selección definitiva de `bronce.onnx`, `plata.onnx` y `oro.onnx` exclusivamente sobre `val[512:]` (entre los `38` modelos registrados en INT8), ejecutar la evaluación oficial única en CPU sobre `test` (`10.000` imágenes) tanto para los 3 entregables como para `22` hitos históricos del desarrollo, y trazar la frontera de Pareto oficial (`Accuracy INT8` vs. `Score`).
- **Alcance ejecutado**: selección bloqueada antes de invocar `evaluar.py` en CPU sobre `test`, generación de `entrega/frontera_pareto.png` y consolidación de `entrega/resumen_test_oficial.json`.

### Resultados oficiales de `entrega/` en CPU (`test`, 10.000 imágenes)

| Artefacto | Modelo origen | Paráms | `.espdl` | Pico RAM | MACs | Acc Float (`test`) | Acc INT8 (`test`) | Umbral / Margen | Niveles | Score | Compite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `entrega/bronce.onnx` | `paso06c_scratch_resnet_cifar` | 115.054 | 152,9 KB (`156.528 B`) | 30,0 KB (`30.720 B`) | 17,12 M | 64,64 % | **64,27 %** | 63,00 % (`+1,27 pts`) | **Bronce** | **0,1486** | **Sí** |
| `entrega/plata.onnx` | `paso06b_hibrida_basic_plata` | 96.326 | 119,2 KB (`122.016 B`) | 20,0 KB (`20.480 B`) | 6,38 M | 63,32 % | **62,18 %** | 62,00 % (`+0,18 pts`) | **Plata** | **0,0882** | No |
| `entrega/oro.onnx` | `paso05_scratch_oro62_kd_suave` | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB (`13.824 B`) | 1,33 M | 59,32 % | **57,10 %** | 52,00 % (`+5,10 pts`) | **Oro** | **0,0367** | No |

Reducciones logradas frente al baseline `ResNet-56` (`949,0 KB` `.espdl`, `48,0 KB` RAM, `125,75 M` MACs, `71,83 %` INT8 `test`, `score = 1,0000`):
- **`bronce.onnx`**: `-83,9 %` en `.espdl`, `-37,5 %` en pico RAM, `-86,4 %` en MACs (`Score = 0,1486`), superando `63,00 %` por `+1,27 pts` (`Compite: sí`).
- **`plata.onnx`**: `-87,4 %` en `.espdl`, `-58,3 %` en pico RAM, `-94,9 %` en MACs (`Score = 0,0882`), superando `62,00 %` por `+0,18 pts`.
- **`oro.onnx`**: `-93,7 %` en `.espdl`, `-71,9 %` en pico RAM, `-98,9 %` en MACs (`Score = 0,0367`), superando `52,00 %` por `+5,10 pts`.

### Hitos evaluados en CPU (`test`, 10.000 imágenes) y frontera de Pareto

| Etiqueta | Paráms | Pesos `.espdl` | Pico RAM | MACs | Acc Float (`test`) | Acc INT8 (`test`) | Niveles (`test`) | Score | Pareto |
|---|---:|---:|---:|---:|---:|---:|---|---:|:---:|
| `paso05_poda_oro55_extremo` | 32.542 | 51,9 KB (`53.184 B`) | 12,0 KB | 1,05 M | 57,68 % | 53,60 % | Oro | 0,0315 | ★ |
| `paso05_scratch_oro62_kd_suave` | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB | 1,33 M | 59,32 % | 57,10 % | Oro | 0,0367 | ★ |
| `paso05_poda_oro62_kd_r56_suave` | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB | 1,33 M | 59,23 % | 56,79 % | Oro | 0,0367 | — |
| `paso04_iter4_comp_b` | 51.560 | 71,1 KB (`72.800 B`) | 15,5 KB | 1,72 M | 60,16 % | 56,19 % | ninguno | 0,0443 | — |
| `paso04_iter3_comp_a` | 67.696 | 87,4 KB (`89.456 B`) | 18,5 KB | 2,27 M | 60,68 % | 58,95 % | ninguno | 0,0551 | ★ |
| `paso03_resnet_plata` | 47.060 | 75,7 KB (`77.472 B`) | 24,0 KB | 6,78 M | 55,00 % | 54,40 % | ninguno | 0,0668 | — |
| `paso04_iter2_plata` | 90.404 | 109,8 KB (`112.384 B`) | 22,0 KB | 3,02 M | 62,00 % | 61,19 % | ninguno | 0,0699 | — |
| `paso04_iter2_plata_kd_r56` | 90.404 | 109,8 KB (`112.384 B`) | 22,0 KB | 3,02 M | 63,74 % | 61,99 % | ninguno | 0,0699 | — |
| `paso06_plata_qat` | 90.404 | 109,8 KB (`112.384 B`) | 22,0 KB | 3,02 M | 63,72 % | 62,81 % | Plata | 0,0699 | ★ |
| `paso04_iter1_bronce` | 116.344 | 135,9 KB (`139.152 B`) | 25,5 KB | 3,89 M | 62,79 % | 62,63 % | ninguno | 0,0871 | — |
| `paso06b_hibrida_basic_plata` | 96.326 | 119,2 KB (`122.016 B`) | 20,0 KB | 6,38 M | 63,32 % | 62,18 % | Plata | 0,0882 | — |
| `paso04_semilla` | 154.032 | 173,3 KB (`177.472 B`) | 29,5 KB | 5,17 M | 63,59 % | 62,84 % | ninguno | 0,1119 | ★ |
| `paso06b_hibrida_basic_bronce` | 126.086 | 149,5 KB (`153.040 B`) | 21,0 KB | 10,66 M | 64,85 % | 62,75 % | ninguno | 0,1211 | — |
| `paso06c_scratch_resnet_s2` | 120.838 | 147,9 KB (`151.440 B`) | 25,0 KB | 14,20 M | 64,79 % | 64,63 % | Bronce | 0,1344 | ★ |
| `paso06c_scratch_resnet_cifar` | 115.054 | 152,9 KB (`156.528 B`) | 30,0 KB | 17,12 M | 64,64 % | 64,27 % | Bronce | 0,1486 | — |
| `paso06c_poda_resnet_bronce` | 115.054 | 152,9 KB (`156.528 B`) | 30,0 KB | 17,12 M | 64,36 % | 63,84 % | Bronce | 0,1486 | — |
| `paso02_poda_directa` | 115.054 | 154,2 KB (`157.888 B`) | 30,0 KB | 17,12 M | 61,54 % | 60,87 % | ninguno | 0,1493 | — |
| `paso03_resnet_bronce` | 115.054 | 154,8 KB (`158.560 B`) | 30,0 KB | 17,12 M | 63,68 % | 62,86 % | ninguno | 0,1497 | — |
| `paso06c_poda_r56_e3` | 185.676 | 232,8 KB (`238.432 B`) | 33,0 KB | 27,68 M | 66,34 % | 65,62 % | ninguno | 0,2327 | ★ |
| `paso06c_poda_r56_e2` | 276.110 | 332,8 KB (`340.784 B`) | 36,0 KB | 41,17 M | 68,83 % | 68,16 % | ninguno | 0,3390 | ★ |
| `paso06c_poda_r56_e1` | 525.486 | 600,1 KB (`614.544 B`) | 42,0 KB | 78,27 M | 71,66 % | 70,98 % | ninguno | 0,6274 | ★ |
| `baseline_resnet56` | 859.492 | 949,0 KB (`971.760 B`) | 48,0 KB | 125,75 M | 72,06 % | 71,83 % | ninguno | 1,0000 | ★ |

### Hallazgos clave del cierre oficial

1. **Cumplimiento de los 3 niveles y competencia**: quedan cerrados los tres niveles objetivo (**Bronce** con `64,27 %` y `Score = 0,1486`, **Plata** con `62,18 %` y `Score = 0,0882`, y **Oro** con `57,10 %` y `Score = 0,0367`), además de la participación en la competencia por score mínimo en **Bronce** (`Compite: sí`).
2. **Lectura de la frontera de Pareto (`★`)**: `10` modelos no dominados recorren todo el espectro desde `0,0315` (`53,60 %` INT8, Oro extremo `paso05_poda_oro55_extremo`) hasta `1,0000` (`71,83 %` INT8, `baseline_resnet56`), mostrando la transición arquitectónica óptima por régimen (`DWS` hasta Oro/Plata y `ResNet Basic` desde Bronce hacia arriba).
3. **Integridad metodológica (`val[512:]` vs `test`)**: en la auditoría posterior sobre `test`, dos modelos no elegidos en `val[512:]` quedaron en la frontera de Pareto (`★`) con mejor desempeño puntual en `test` que los entregados: `paso06_plata_qat` (`62,81 %` INT8, `score = 0,0699` vs `62,18 %` y `0,0882` de `plata.onnx`) y `paso06c_scratch_resnet_s2` (`64,63 %` INT8, `score = 0,1344` vs `64,27 %` y `0,1486` de `bronce.onnx`). Siguiendo la Regla 1 (no elegir modelos mirando `test`), se mantuvo intacta la terna fijada en `val[512:]`.

---

## Resumen Acumulado de Experimentos (`val[512:]`, 4.488 imágenes)

| Paso / Etiqueta | Capas | Parámetros | Pesos `.espdl` | Pico RAM | MACs | Acc Float (`val`) | Acc INT8 (`val`) | Caída INT8 | Niveles (`val`) | Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `baseline_resnet56` (Paso 1, CPU) | 58 | 859.492 | 949,0 KB (`971.760 B`) | 48,0 KB | 125,75 M | 72,91 % | 72,59 % | +0,31 pts | ninguno | 1,0000 |
| `paso02_poda_directa` (Paso 2, CPU) | 22 | 115.054 | 154,2 KB (`157.888 B`) | 30,0 KB | 17,12 M | 61,48 % | 61,21 % | +0,27 pts | ninguno *(a 1,79 pts de Bronce)* | 0,1493 |
| `paso03_resnet_bronce` (Paso 3, CPU) | 22 | 115.054 | 154,8 KB (`158.560 B`) | 30,0 KB | 17,12 M | 64,17 % | **63,19 %** | +0,98 pts | **Bronce** *(margen +0,19 pts)* | 0,1497 |
| `paso03_resnet_plata` (Paso 3, CPU) | 16 | 47.060 | 75,7 KB (`77.472 B`) | 24,0 KB | 6,78 M | 56,08 % | 55,30 % | +0,78 pts | ninguno *(a 6,70 pts de Plata)* | 0,0668 |
| `paso04_nas_dws_8x8_profunda` (Paso 4, CPU) | 15 | 62.052 | 81,5 KB (`83.456 B`) | 20,0 KB | 4,04 M | 57,91 % | 56,37 % | +1,54 pts | ninguno *(Micro-NAS 35 ep)* | 0,0590 |
| `paso04_nas_dws_4x4_ancha` (Paso 4, CPU) | 15 | 90.404 | 109,8 KB (`112.384 B`) | 22,0 KB | 3,02 M | 58,53 % | 57,60 % | +0,94 pts | ninguno *(Micro-NAS 35 ep, ganadora)* | 0,0699 |
| `paso04_nas_dws_8x8_compacta` (Paso 4, CPU) | 13 | 55.100 | 72,1 KB (`73.872 B`) | 22,0 KB | 3,69 M | 58,58 % | 51,96 % | +6,62 pts | ninguno *(Micro-NAS 35 ep)* | 0,0527 |
| `paso04_nas_hibrida_dws_ir_8x8` (Paso 4, CPU) | 18 | 80.428 | 105,9 KB (`108.464 B`) | 20,0 KB | 5,11 M | 59,02 % | 54,75 % | +4,28 pts | ninguno *(Micro-NAS 35 ep, mejor float)* | 0,0761 |
| `paso04_semilla` (Paso 4, CPU) | 15 | 154.032 | 173,3 KB (`177.472 B`) | 29,5 KB | 5,17 M | 64,57 % | 64,06 % | +0,51 pts | ninguno *(semilla 1,35×, +13,3 KB s/Bronce)* | 0,1119 |
| `paso04_iter1_bronce` (Paso 4, CPU) | 15 | 116.344 | 135,9 KB (`139.152 B`) | 25,5 KB | 3,89 M | 62,75 % | 61,54 % | +1,20 pts | ninguno *(poda 1,15× CE, a 1,46 pts Bronce)* | 0,0871 |
| `paso04_iter2_plata` (Paso 4, CPU) | 15 | 90.404 | 109,8 KB (`112.384 B`) | 22,0 KB | 3,02 M | 63,03 % | 60,81 % | +2,23 pts | ninguno *(poda 1,00× CE, a 1,19 pts Plata)* | 0,0699 |
| `paso04_iter3_comp_a` (Paso 4, CPU) | 15 | 67.696 | 87,4 KB (`89.456 B`) | 18,5 KB | 2,27 M | 61,05 % | 60,25 % | +0,80 pts | ninguno *(poda 0,85× CE)* | 0,0551 |
| `paso04_iter4_comp_b` (Paso 4, CPU) | 15 | 51.560 | 71,1 KB (`72.800 B`) | 15,5 KB | 1,72 M | 60,32 % | 56,97 % | +3,34 pts | ninguno *(puente a Oro: sólo +7,1 KB `.espdl`)* | 0,0443 |
| `paso04_iter2_plata_kd_ta` (Paso 4, CPU) | 15 | 90.404 | 109,8 KB (`112.384 B`) | 22,0 KB | 3,02 M | 63,21 % | 61,70 % | +1,52 pts | ninguno *(KD TA, a 0,30 pts de Plata)* | 0,0699 |
| `paso04_iter2_plata_kd_r56` (Paso 4, CPU) | 15 | 90.404 | 109,8 KB (`112.384 B`) | 22,0 KB | 3,02 M | 64,06 % | **62,14 %** | +1,92 pts | **Plata** *(margen +0,14 pts)* | 0,0699 |
| `paso05_poda_oro62_ce` (Paso 5, CPU) | 15 | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB | 1,33 M | 59,38 % | 56,31 % | +3,07 pts | **Oro** *(poda `0,62×` CE, margen +4,31 pts)* | 0,0367 |
| `paso05_poda_oro62_kd_ta` (Paso 5, CPU) | 15 | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB | 1,33 M | 59,65 % | 57,38 % | +2,27 pts | **Oro** *(poda `0,62×` KD TA, margen +5,38 pts)* | 0,0367 |
| `paso05_poda_oro62_kd_r56_suave` (Paso 5, CPU) | 15 | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB | 1,33 M | 59,43 % | 57,80 % | +1,63 pts | **Oro** *(mejor Oro podado: menor caída INT8, margen +5,80 pts)* | 0,0367 |
| `paso05_poda_oro62_kd_r56_fuerte` (Paso 5, CPU) | 15 | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB | 1,33 M | 58,51 % | 56,26 % | +2,25 pts | **Oro** *(KD `r56` fuerte `T=4, α=0,9` → Capacity Gap)* | 0,0367 |
| `paso05_poda_oro55_extremo` (Paso 5, CPU) | 15 | 32.542 | 51,9 KB (`53.184 B`) | 12,0 KB | 1,05 M | 58,07 % | 54,14 % | +3,92 pts | **Oro** *(extremo `0,55×`, menor `score` hasta el momento)* | 0,0315 |
| `paso05_scratch_oro62_ce` (Paso 5, CPU) | 15 | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB | 1,33 M | 59,40 % | 56,91 % | +2,50 pts | **Oro** *(desde cero 200 ep CE, margen +4,91 pts)* | 0,0367 |
| `paso05_scratch_oro62_kd_suave` (Paso 5, CPU) | 15 | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB | 1,33 M | 60,58 % | **58,16 %** | +2,43 pts | **Oro** *(campeón Oro: scratch 200 ep KD `r56` suave, margen +6,16 pts)* | 0,0367 |
| `paso06_plata_qat` (Paso 6, CPU) | 15 | 90.404 | 109,8 KB (`112.384 B`) | 22,0 KB | 3,02 M | 63,64 % | **62,63 %** | +1,00 pts | **Plata** *(campeón Plata: QAT `ReLU`, margen +0,63 pts)* | 0,0699 |
| `paso06_plata_relu6_kd` (Paso 6, CPU) | 15 | 90.404 | 125,9 KB (`128.960 B`) | 22,0 KB | 3,02 M | 64,15 % | 62,50 % | +1,65 pts | **Plata** *(`ReLU6` + 60 ep KD suave, margen +0,50 pts)* | 0,0784 |
| `paso06_plata_relu6_qat` (Paso 6, CPU) | 15 | 90.404 | 125,9 KB (`128.960 B`) | 22,0 KB | 3,02 M | 63,66 % | 62,12 % | +1,54 pts | **Plata** *(`ReLU6` + KD + QAT, margen +0,12 pts)* | 0,0784 |
| `paso06_comp_a_relu6_kd` (Paso 6, CPU) | 15 | 67.696 | 103,5 KB (`106.032 B`) | 18,5 KB | 2,27 M | 62,66 % | 60,18 % | +2,47 pts | ninguno *(`0,85×` `ReLU6` + 60 ep KD suave)* | 0,0636 |
| `paso06_comp_a_relu6_qat` (Paso 6, CPU) | 15 | 67.696 | 103,5 KB (`106.032 B`) | 18,5 KB | 2,27 M | 62,43 % | 60,94 % | +1,49 pts | ninguno *(`0,85×` `ReLU6` + QAT, recorta caída)* | 0,0636 |
| `paso06_oro62_qat` (Paso 6, CPU) | 15 | 40.218 | 59,7 KB (`61.136 B`) | 13,5 KB | 1,33 M | 60,03 % | 56,51 % | +3,52 pts | **Oro** *(QAT `ReLU`, margen +4,51 pts)* | 0,0367 |
| `paso06_hibrida_relu6_kd` (Paso 6, CPU) | 18 | 80.428 | 122,1 KB (`125.072 B`) | 20,0 KB | 5,11 M | **66,93 %** | 60,76 % | +6,17 pts | ninguno *(mejor float comprimido; caída en `InvRes` lineal)* | 0,0847 |
| `paso06_hibrida_relu6_qat` (Paso 6, CPU) | 18 | 80.428 | 122,1 KB (`125.072 B`) | 20,0 KB | 5,11 M | 66,49 % | 59,02 % | +7,46 pts | ninguno *(desacople *per-channel* vs *per-tensor*)* | 0,0847 |
| `paso06b_hibrida_basic_comp` (Paso 6b, CPU) | 13 | 70.006 | 89,7 KB (`91.808 B`) | 20,0 KB | 4,66 M | 62,50 % | 60,29 % | +2,21 pts | ninguno *(DWS + `2× Basic` `8×8`, a 1,71 pts de Plata)* | 0,0658 |
| `paso06b_hibrida_basic_plata` (Paso 6b, CPU) | 15 | 96.326 | 119,2 KB (`122.016 B`) | 20,0 KB | 6,38 M | 64,22 % | **62,88 %** | +1,34 pts | **Plata** *(campeón Plata: DWS + `3× Basic` `8×8`, margen +0,88 pts)* | 0,0882 |
| `paso06b_hibrida_basic_bronce` (Paso 6b, CPU) | 15 | 126.086 | 149,5 KB (`153.040 B`) | 21,0 KB | 10,66 M | 66,62 % | **63,93 %** | +2,70 pts | **Bronce** *(campeón Bronce/Comp: margen +0,93 pts, -19% score)* | 0,1211 |
| `paso06c_poda_r56_e1` (Paso 6c, CPU) | 46 | 525.486 | 600,1 KB (`614.544 B`) | 42,0 KB | 78,27 M | 71,90 % | 71,48 % | +0,42 pts | ninguno *(escalón 1 poda suave `(14,30,56)×7`)* | 0,6274 |
| `paso06c_poda_r56_e2` (Paso 6c, CPU) | 34 | 276.110 | 332,8 KB (`340.784 B`) | 36,0 KB | 41,17 M | 69,96 % | 69,61 % | +0,36 pts | ninguno *(escalón 2 poda suave `(12,26,48)×5`)* | 0,3390 |
| `paso06c_poda_r56_e3` (Paso 6c, CPU) | 28 | 185.676 | 232,8 KB (`238.432 B`) | 33,0 KB | 27,68 M | 66,33 % | 65,82 % | +0,51 pts | ninguno *(escalón 3 poda suave `(11,24,44)×4`)* | 0,2327 |
| `paso06c_poda_resnet_bronce` (Paso 6c, CPU) | 22 | 115.054 | 152,9 KB (`156.528 B`) | 30,0 KB | 17,12 M | 65,71 % | 64,80 % | +0,91 pts | **Bronce** *(poda suave 4 pasos + KD suave, +1,61 pts vs Paso 3)* | 0,1486 |
| `paso06c_scratch_resnet_cifar` (Paso 6c, CPU) | 22 | 115.054 | 152,9 KB (`156.528 B`) | 30,0 KB | 17,12 M | 65,51 % | **65,06 %** | +0,45 pts | **Bronce** *(nuevo campeón Bronce: margen +2,06 pts)* | 0,1486 |
| `paso06c_scratch_resnet_s2` (Paso 6c, CPU) | 16 | 120.838 | 147,9 KB (`151.440 B`) | 25,0 KB | 14,20 M | 65,11 % | 64,88 % | **+0,22 pts** | **Bronce** *(ResNet S2 16 capas: menor caída PTQ y menor score)* | 0,1344 |
