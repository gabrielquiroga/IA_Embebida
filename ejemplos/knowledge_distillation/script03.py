"""
Sección 12 — Knowledge Distillation: KD por activaciones (FitNets) (Avanzado)
=============================================================================
El alumno imita una capa intermedia del profesor, no solo sus salidas.
  - Profesor: CNN de 3 convoluciones (32, 64, 128) y 2 lineales.
  - Alumno: CNN chica (8, 16, 32 canales + 1 lineal).
  - Capa imitada: conv2. El profesor tiene 64 canales de 14x14 y el alumno 16 de 14x14.

Como los canales no coinciden, un proyector (conv 1x1, 16 -> 64) lleva la activación
del alumno al espacio del profesor. La pérdida de activaciones es el MSE relativo
entre esa proyección y la activación del profesor. El proyector se entrena junto con el
alumno y se descarta al terminar: no se despliega.

Nota: el FitNets original entrena en dos etapas (primero la capa intermedia, después
las salidas). Acá es una sola etapa, para que todas las variantes tengan las mismas épocas.

Variantes (mismas épocas, optimizador Adam, LR, datos y semillas; solo cambia la pérdida):
  - sin_kd:               CE
  - salidas:              KD por salidas (T=4, α=0.7)
  - activaciones:         CE + β · pérdida de activaciones
  - salidas_activaciones: KD por salidas + β · pérdida de activaciones

Además mide cuánto se parece el mapa de atención del alumno al del profesor en conv2
(coseno medio sobre todo el test) y guarda los mapas de una Camisa para las figuras.
El profesor se calcula en cada paso. No genera figuras: las hace kd_figuras.py a partir del JSON.

Uso:
    cd examples/knowledge_distillation
    uv run python script03.py        # guarda outputs/kd_activaciones.json
"""

import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from kd_utils import (
    CNNChica,
    activaciones,
    datos_en_memoria,
    entrenar,
    logits_de,
    mapa_atencion,
    media_desvio,
    obtener_profesor,
    perdida_activaciones,
    perdida_kd,
)
from pytorch_utils import count_macs, count_parameters, evaluate, save_results, set_reproducibility
from script01 import elegir_ejemplos

EPOCHS_PROFESOR = 10
EPOCHS = 10
LR = 1e-3
BATCH = 256
T = 4.0
ALPHA = 0.7
BETA = 1.0
CAPA_HINT = "conv2"
SEMILLAS = [0, 1, 2]
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

VARIANTES = ["sin_kd", "salidas", "activaciones", "salidas_activaciones"]
USAN_ACTIVACIONES = ("activaciones", "salidas_activaciones")


# ---------------------------------------------------------------------------
# Proyector, pasos de entrenamiento y métricas
# ---------------------------------------------------------------------------


def Proyector(c_alumno: int, c_profesor: int) -> nn.Module:
    """Conv 1x1 que lleva los canales del alumno a los del profesor. Solo se usa al entrenar."""
    return nn.Conv2d(c_alumno, c_profesor, 1)


def paso_variante(nombre: str, alumno, profesor, proyector):
    """Paso de entrenamiento de una variante. El profesor se calcula en cada paso, sin gradiente."""
    if nombre not in VARIANTES:
        raise ValueError(f"Variante desconocida: {nombre}")
    if nombre in USAN_ACTIVACIONES and proyector is None:
        raise ValueError(f"La variante {nombre} necesita un proyector.")

    def paso(X, y, idx):
        if nombre == "sin_kd":
            return F.cross_entropy(alumno(X), y)
        if nombre == "salidas":
            with torch.no_grad():
                logits_p = profesor(X)
            return perdida_kd(alumno(X), logits_p, y, T, ALPHA)
        with torch.no_grad():
            logits_p, (act_p,) = activaciones(profesor, X, [CAPA_HINT])
        logits_a, (act_a,) = activaciones(alumno, X, [CAPA_HINT])
        hint = perdida_activaciones(proyector(act_a), act_p)
        base = F.cross_entropy(logits_a, y) if nombre == "activaciones" else perdida_kd(logits_a, logits_p, y, T, ALPHA)
        return base + BETA * hint

    return paso


@torch.no_grad()
def parecido(alumno, profesor, test_loader) -> float:
    """Coseno medio entre los mapas de atención de alumno y profesor en CAPA_HINT, sobre todo el test."""
    alumno.eval()
    profesor.eval()
    total, n = 0.0, 0
    for X, _ in test_loader:
        ma = mapa_atencion(activaciones(alumno, X, [CAPA_HINT])[1][0])
        mp = mapa_atencion(activaciones(profesor, X, [CAPA_HINT])[1][0])
        total += (ma * mp).sum(dim=1).sum().item()
        n += len(X)
    return total / n


def entrenar_variante(nombre, semilla, profesor, train_loader, test_loader, c_profesor):
    """Entrena un alumno nuevo con una variante. Devuelve (accuracy final, parecido, alumno)."""
    set_reproducibility(semilla)
    alumno = CNNChica()
    proyector = Proyector(alumno.conv2.out_channels, c_profesor) if nombre in USAN_ACTIVACIONES else None
    extra = list(proyector.parameters()) if proyector is not None else []
    # Crear el proyector consume números aleatorios: se vuelve a fijar la semilla para que
    # todas las variantes de esta semilla vean los batches en el mismo orden.
    set_reproducibility(semilla)
    accs = entrenar(alumno, train_loader, test_loader, EPOCHS, LR,
                    paso_variante(nombre, alumno, profesor, proyector), extra=extra)
    return accs[-1], parecido(alumno, profesor, test_loader), alumno


def fmt(valores, pct=True):
    m, d = media_desvio(valores)
    return f"{100 * m:.2f} ± {100 * d:.2f} %" if pct else f"{m:.3f} ± {d:.3f}"


@torch.no_grad()
def mapa_14x14(modelo, x):
    modelo.eval()
    return mapa_atencion(activaciones(modelo, x, [CAPA_HINT])[1][0])[0].reshape(14, 14).tolist()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    set_reproducibility(42)
    print("=" * 70)
    print("Sección 12 — KD por activaciones (FitNets)")
    print("=" * 70)

    train_loader, test_loader, _ = datos_en_memoria(BATCH)
    X_test, y_test = test_loader.dataset.tensors

    print("\n[1] Profesor")
    profesor = obtener_profesor(train_loader, test_loader, EPOCHS_PROFESOR, LR)
    acc_profesor = evaluate(profesor, test_loader, torch.device("cpu"))
    p_params, p_macs = sum(p.numel() for p in profesor.parameters()), count_macs(profesor)
    c_profesor = profesor.get_submodule(CAPA_HINT).out_channels
    ref = CNNChica()
    c_alumno = ref.get_submodule(CAPA_HINT).out_channels
    proyector_params = count_parameters(Proyector(c_alumno, c_profesor))
    print(f"Profesor: acc {100 * acc_profesor:.2f} %  params {p_params:,}  MACs {p_macs:,}")
    print(f"Alumno: params {count_parameters(ref):,}  MACs {count_macs(ref):,}")
    print(f"Capa imitada {CAPA_HINT}: profesor {c_profesor}x14x14, alumno {c_alumno}x14x14, "
          f"proyector {proyector_params:,} params")

    res = {
        "config": {
            "capa_hint": CAPA_HINT, "forma_profesor": [c_profesor, 14, 14], "forma_alumno": [c_alumno, 14, 14],
            "beta": BETA, "T": T, "alpha": ALPHA, "epocas": EPOCHS, "semillas": SEMILLAS,
        },
        "profesor": {"params": p_params, "macs": p_macs, "acc": acc_profesor},
        "alumno": {"params": count_parameters(ref), "macs": count_macs(ref)},
        "proyector_params": proyector_params,
        "variantes": {},
    }

    print("\n[2] Variantes de KD")
    modelos_seed0 = {}
    tiempos = {}
    for nombre in VARIANTES:
        accs, pars = [], []
        t0 = time.time()
        for s in SEMILLAS:
            print(f"\n--- {nombre} · semilla {s} ---")
            acc, par, modelo = entrenar_variante(nombre, s, profesor, train_loader, test_loader, c_profesor)
            accs.append(acc)
            pars.append(par)
            if s == SEMILLAS[0]:
                modelos_seed0[nombre] = modelo
        tiempos[nombre] = (time.time() - t0) / len(SEMILLAS)
        res["variantes"][nombre] = {"acc": accs, "parecido": pars}

    print("\n[3] Mapas de atención de una Camisa")
    ejemplo = elegir_ejemplos(logits_de(profesor, X_test), X_test, y_test)[0]
    imagen = torch.tensor(ejemplo["imagen"])
    x = ((imagen - 0.5) / 0.5)[None, None]
    res["mapas"] = {
        "imagen": ejemplo["imagen"],
        "profesor": mapa_14x14(profesor, x),
        "sin_kd": mapa_14x14(modelos_seed0["sin_kd"], x),
        "activaciones": mapa_14x14(modelos_seed0["activaciones"], x),
    }

    print("\n" + "=" * 70)
    print(f"RESUMEN (media ± desvío, {len(SEMILLAS)} semillas, accuracy de test)")
    print("=" * 70)
    print(f"Profesor: {100 * acc_profesor:.2f} %  ({p_params:,} params)")
    print(f"Alumno: {res['alumno']['params']:,} params")
    print(f"\n{'variante':<22}{'accuracy':<18}{'parecido de mapas':<22}{'s por entrenamiento'}")
    for nombre, r in res["variantes"].items():
        print(f"{nombre:<22}{fmt(r['acc']):<18}{fmt(r['parecido'], pct=False):<22}{tiempos[nombre]:.0f}")
    print(f"\nEl proyector suma {proyector_params:,} parámetros solo durante el entrenamiento. "
          "No se despliega: el alumno final es el mismo.")

    salida = OUTPUT_DIR / "kd_activaciones.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    save_results(str(salida), res)
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
