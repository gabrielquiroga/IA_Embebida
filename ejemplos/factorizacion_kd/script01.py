"""
Tema extra 22 — Achicar con factorización y recuperar con KD (Avanzado)
==========================================================================
Tucker-2 comprime una CNN ya entrenada, pero baja la accuracy. Un fine-tuning corto la
recupera. La pregunta: ¿destilar del modelo original recupera más que el fine-tuning normal?

  - Profesor: el baseline sin comprimir (CNNBase, 3 convoluciones de 16, 32 y 64 canales).
  - Alumno: el mismo baseline con Tucker-2 en conv2 y conv3 (RATIO de los canales).

Tucker-2 conserva C_in y C_out de cada capa: solo comprime por dentro. Por eso la
activación de conv1, conv2 y conv3 tiene la misma forma en profesor y alumno, y se
comparan capa por capa sin proyector.

Todas las variantes parten de una copia del mismo modelo comprimido y hacen el mismo
fine-tuning (EPOCHS_FT épocas, Adam, LR_FT, mismos datos y semillas). Se entrenan todos los
parámetros del alumno (conv1, las convs de Tucker-2 y fc); el profesor queda congelado.
Solo cambia la pérdida:
  - etiquetas:            CE (el fine-tuning de siempre)
  - salidas:              KD por salidas (T=4, α=0.7)
  - salidas_activaciones: KD por salidas + β · pérdida de activaciones en conv1, conv2 y conv3
  - sin_etiquetas:        lo mismo, pero sin usar las etiquetas (solo el profesor)

conv1 no se factoriza: al empezar es igual en los dos modelos y su término vale 0.
Durante el fine-tuning ese término mantiene conv1 cerca de la del profesor.

La referencia de lo que se puede recuperar es "baseline + FT": el baseline sin comprimir con
el mismo fine-tuning (EPOCHS_FT épocas más con CE, todos los parámetros).
El profesor se calcula en cada paso.
No genera figuras: las hace presentations/scripts/factorizacion_kd_figuras.py a partir del JSON.

Uso:
    cd examples/factorizacion_kd
    uv run python script01.py        # guarda outputs/factorizacion_kd.json
"""

import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from kd_utils import activaciones, datos_en_memoria, entrenar, media_desvio, perdida_activaciones, perdida_kd
from pytorch_utils import count_macs, evaluate, save_results, set_reproducibility

EPOCHS_TRAIN = 10
EPOCHS_FT = 5
LR = 1e-3
LR_FT = LR / 5
# Fracción de canales que conserva Tucker-2. Elegido midiendo el fine-tuning con etiquetas (3 semillas):
# con 0.25 queda 1.2 puntos debajo de "baseline + FT" (poco margen); con 0.125, 3.6 puntos.
RATIO = 0.125
BATCH = 256
CAPAS = ["conv1", "conv2", "conv3"]
BETA = 1.0
T = 4.0
ALPHA = 0.7
SEMILLAS = [0, 1, 2]
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

VARIANTES = ["etiquetas", "salidas", "salidas_activaciones", "sin_etiquetas"]
USAN_ACTIVACIONES = ("salidas_activaciones", "sin_etiquetas")


# ---------------------------------------------------------------------------
# Arquitectura y Tucker-2
# (copia de examples/factorization/script02.py, para que el script sea autocontenido)
# ---------------------------------------------------------------------------

class CNNBase(nn.Module):
    """
    Conv(1→16, 3×3) → pool → Conv(16→32, 3×3) → pool → Conv(32→64, 3×3) → pool → Linear(576→10).
    Las convoluciones tienen el 80 % de los parámetros y casi todos los MACs.
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)    # 28×28
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)   # 14×14
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)   # 7×7
        self.pool  = nn.MaxPool2d(2)
        self.fc    = nn.Linear(64 * 3 * 3, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))      # 64×3×3
        return self.fc(x.flatten(1))


def tucker2(conv: nn.Conv2d, rango_out: int, rango_in: int) -> nn.Sequential:
    """
    Descompone una Conv2d con HOSVD en tres convs:
      1×1 (C_in→R_in, U_inᵀ) → k×k (R_in→R_out, núcleo G) → 1×1 (R_out→C_out, U_out).
    La k×k lleva el stride y el padding originales; la última, el bias original.
    """
    W = conv.weight.data                                   # (C_out, C_in, kH, kW)
    c_out, c_in, kh, kw = W.shape
    rango_out = max(1, min(rango_out, c_out, c_in * kh * kw))
    rango_in  = max(1, min(rango_in,  c_in,  c_out * kh * kw))

    # Vectores singulares de cada "desplegado" (unfolding) del tensor
    U_out = torch.linalg.svd(W.reshape(c_out, -1), full_matrices=False)[0][:, :rango_out]
    U_in  = torch.linalg.svd(W.permute(1, 0, 2, 3).reshape(c_in, -1), full_matrices=False)[0][:, :rango_in]

    # Núcleo: G = W ×₁ U_outᵀ ×₂ U_inᵀ → (R_out, R_in, kH, kW)
    G = torch.einsum("oihw,or,is->rshw", W, U_out, U_in)

    entrada = nn.Conv2d(c_in, rango_in, 1, bias=False)
    nucleo  = nn.Conv2d(rango_in, rango_out, (kh, kw), stride=conv.stride, padding=conv.padding,
                        dilation=conv.dilation, bias=False)
    salida  = nn.Conv2d(rango_out, c_out, 1, bias=conv.bias is not None)
    with torch.no_grad():
        entrada.weight.copy_(U_in.T.reshape(rango_in, c_in, 1, 1))
        nucleo.weight.copy_(G)
        salida.weight.copy_(U_out.reshape(c_out, rango_out, 1, 1))
        if conv.bias is not None:
            salida.bias.copy_(conv.bias.data)
    return nn.Sequential(entrada, nucleo, salida).to(W.device)


def aplicar_tucker2(modelo: CNNBase, ratio: float) -> nn.Module:
    """Copia el modelo y aplica Tucker-2 a conv2 y conv3 conservando `ratio` de los canales."""
    copia = copy.deepcopy(modelo)
    for nombre in ("conv2", "conv3"):
        conv = getattr(modelo, nombre)
        r_out = max(1, int(conv.out_channels * ratio))
        r_in  = max(1, int(conv.in_channels * ratio))
        setattr(copia, nombre, tucker2(conv, r_out, r_in))
    return copia


# ---------------------------------------------------------------------------
# Pasos de fine-tuning
# ---------------------------------------------------------------------------

def paso_ft(nombre: str, alumno, profesor):
    """Paso de fine-tuning de una variante. El profesor se calcula en cada paso, sin gradiente."""
    if nombre not in VARIANTES:
        raise ValueError(f"Variante desconocida: {nombre}")

    def paso(X, y, idx):
        if nombre == "etiquetas":
            return F.cross_entropy(alumno(X), y)
        if nombre == "salidas":
            with torch.no_grad():
                logits_p = profesor(X)
            return perdida_kd(alumno(X), logits_p, y, T, ALPHA)
        with torch.no_grad():
            logits_p, acts_p = activaciones(profesor, X, CAPAS)
        logits_a, acts_a = activaciones(alumno, X, CAPAS)
        hints = sum(perdida_activaciones(a, p) for a, p in zip(acts_a, acts_p))
        # sin_etiquetas no usa y: solo el término blando del profesor
        base = perdida_kd(logits_a, logits_p, y if nombre == "salidas_activaciones" else None, T, ALPHA)
        return base + BETA * hints

    return paso


def fine_tuning(nombre, semilla, comprimido, profesor, train_loader, test_loader):
    """Fine-tuning de una copia del comprimido. Devuelve la curva de accuracy (época 0 incluida).

    Se entrenan todos los parámetros del alumno: conv1, las tres convs de cada Tucker-2 y fc.
    El comprimido sale de una copia del profesor congelado, así que hay que reactivar el gradiente.
    """
    alumno = copy.deepcopy(comprimido).requires_grad_(True)
    set_reproducibility(semilla)  # mismo orden de batches para todas las variantes de esta semilla
    return entrenar(alumno, train_loader, test_loader, EPOCHS_FT, LR_FT,
                    paso_ft(nombre, alumno, profesor), evaluar_inicio=True)


def fmt(valores):
    m, d = media_desvio(valores)
    return f"{100 * m:.2f} ± {100 * d:.2f} %"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    set_reproducibility(42)
    print("=" * 70)
    print("Tema extra 22 — Achicar con factorización (Tucker-2) y recuperar con KD")
    print("=" * 70)
    cpu = torch.device("cpu")
    train_loader, test_loader, _ = datos_en_memoria(BATCH)

    print("\n[1] Baseline (el profesor)")
    set_reproducibility(42)
    profesor = CNNBase()
    entrenar(profesor, train_loader, test_loader, EPOCHS_TRAIN, LR,
             lambda X, y, idx: F.cross_entropy(profesor(X), y))
    profesor.eval().requires_grad_(False)
    acc_base = evaluate(profesor, test_loader, cpu)
    b_params, b_macs = sum(p.numel() for p in profesor.parameters()), count_macs(profesor)
    print(f"Baseline: acc {100 * acc_base:.2f} %  params {b_params:,}  MACs {b_macs:,}")

    print(f"\n[2] Tucker-2 con RATIO = {RATIO}")
    comprimido = aplicar_tucker2(profesor, RATIO)
    acc_sin_ft = evaluate(comprimido, test_loader, cpu)
    c_params, c_macs = sum(p.numel() for p in comprimido.parameters()), count_macs(comprimido)
    rangos = {n: [getattr(comprimido, n)[0].out_channels, getattr(comprimido, n)[1].out_channels]
              for n in ("conv2", "conv3")}
    print(f"Comprimido sin fine-tuning: acc {100 * acc_sin_ft:.2f} %  params {c_params:,}  MACs {c_macs:,}")
    print(f"Rangos (R_in, R_out): {rangos}")

    print(f"\n[3] Baseline + fine-tuning con CE ({EPOCHS_FT} épocas)")
    acc_ft = []
    for s in SEMILLAS:
        print(f"\n--- baseline + FT · semilla {s} ---")
        base = copy.deepcopy(profesor).requires_grad_(True)
        set_reproducibility(s)
        accs = entrenar(base, train_loader, test_loader, EPOCHS_FT, LR_FT,
                        lambda X, y, idx: F.cross_entropy(base(X), y))
        acc_ft.append(accs[-1])

    print("\n[4] Fine-tuning del comprimido")
    res = {
        "config": {"epocas_train": EPOCHS_TRAIN, "epocas_ft": EPOCHS_FT, "lr_ft": LR_FT, "ratio": RATIO,
                   "capas": CAPAS, "beta": BETA, "T": T, "alpha": ALPHA, "semillas": SEMILLAS},
        "baseline": {"params": b_params, "macs": b_macs, "acc": acc_base, "acc_ft": acc_ft},
        "comprimido": {"params": c_params, "macs": c_macs, "rangos": rangos, "acc_sin_ft": acc_sin_ft},
        "variantes": {},
    }
    tiempos = {}
    for nombre in VARIANTES:
        t0 = time.time()
        curvas = []
        for s in SEMILLAS:
            print(f"\n--- {nombre} · semilla {s} ---")
            curvas.append(fine_tuning(nombre, s, comprimido, profesor, train_loader, test_loader))
        tiempos[nombre] = (time.time() - t0) / len(SEMILLAS)
        res["variantes"][nombre] = {"curvas": curvas}

    print("\n" + "=" * 70)
    print(f"RESUMEN (media ± desvío, {len(SEMILLAS)} semillas, accuracy de test)")
    print("=" * 70)
    print(f"Baseline: {100 * acc_base:.2f} %  ({b_params:,} params, {b_macs:,} MACs)")
    print(f"Comprimido (RATIO {RATIO}): {c_params:,} params ({100 * c_params / b_params:.1f} %), "
          f"{c_macs:,} MACs ({100 * c_macs / b_macs:.1f} %)")
    print(f"Comprimido sin fine-tuning: {100 * acc_sin_ft:.2f} %")
    print(f"\n{'variante':<24}{'final':<18}{'tras 1 época':<18}{'s por FT'}")
    print(f"{'baseline + FT (CE)':<24}{fmt(acc_ft):<18}{'—':<18}—")
    for nombre, r in res["variantes"].items():
        finales = [c[-1] for c in r["curvas"]]
        una = [c[1] for c in r["curvas"]]
        print(f"{nombre:<24}{fmt(finales):<18}{fmt(una):<18}{tiempos[nombre]:.0f}")

    salida = OUTPUT_DIR / "factorizacion_kd.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    save_results(str(salida), res)
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
