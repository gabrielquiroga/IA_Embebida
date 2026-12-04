"""
Sección 12 — Knowledge Distillation: KD por salidas (Avanzado)
===============================================================
Compara dos alumnos chicos entrenados con y sin KD por salidas (soft targets):
  - Profesor: CNN de 3 convoluciones (32, 64, 128) y 2 lineales.
  - Alumnos: MLP (784-64-32-16-10) y CNN chica (8, 16, 32 canales + 1 lineal).

La pérdida de KD es:
  (1-α) · CE(alumno, y) + α · T² · KL(profesor ‖ alumno), ambos suavizados por T.

Experimentos (todas las variantes de cada uno usan las mismas épocas, optimizador
Adam, LR, datos y semillas; solo cambia la pérdida):
  1. Cada alumno sin KD y con KD (T=4, α=0.7), con 3 semillas.
  2. Barrido de temperatura T en {1, 2, 4, 8}.
  3. Pocos datos: 10 % del train, con y sin KD.
  4. Ejemplos de logits del profesor y matrices de confusión
     (¿el MLP con KD se equivoca como el profesor?).

Los logits del profesor se calculan una sola vez sobre el train completo.
No genera figuras: las hace kd_figuras.py a partir del JSON.

Uso:
    cd examples/knowledge_distillation
    uv run python script01.py        # ~17 min en CPU; guarda outputs/kd_salidas.json
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from kd_utils import (
    MLP,
    CNNChica,
    datos_en_memoria,
    entrenar,
    logits_de,
    media_desvio,
    obtener_profesor,
    perdida_kd,
)
from pytorch_utils import count_macs, count_parameters, evaluate, save_results, set_reproducibility

EPOCHS_PROFESOR = 10
EPOCHS = 10
LR = 1e-3
BATCH = 256
T = 4.0
ALPHA = 0.7
TEMPERATURAS = [1, 2, 4, 8]
FRACCION_POCOS = 0.1
EPOCHS_POCOS = 30
SEMILLAS = [0, 1, 2]
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

ALUMNOS = {"mlp": MLP, "cnn_chica": CNNChica}
CLASES = ["Remera", "Pantalón", "Pullover", "Vestido", "Abrigo", "Sandalia", "Camisa", "Zapatilla", "Bolso", "Bota"]


# ---------------------------------------------------------------------------
# Pasos de entrenamiento y utilidades
# ---------------------------------------------------------------------------


def paso_kd(alumno, logits_prof: torch.Tensor, T: float, alpha: float):
    """Paso con KD. Usa el logit del profesor de cada imagen del batch (logits_prof[idx])."""
    return lambda X, y, idx: perdida_kd(alumno(X), logits_prof[idx], y, T, alpha)


def paso_ce(alumno):
    """Paso sin KD: solo entropía cruzada con las etiquetas."""
    return lambda X, y, idx: F.cross_entropy(alumno(X), y)


@torch.no_grad()
def confusiones(modelo, test_loader) -> np.ndarray:
    """Matriz de confusión 10x10 (fila = clase real, columna = predicha), normalizada por fila."""
    modelo.eval()
    c = np.zeros((10, 10))
    for X, y in test_loader:
        pred = modelo(X).argmax(1)
        for real, p in zip(y.tolist(), pred.tolist()):
            c[real, p] += 1
    return c / c.sum(axis=1, keepdims=True)


def entrenar_alumno(nombre, semilla, hacer_paso, train_loader, test_loader, epocas):
    """Entrena un alumno nuevo. Devuelve (accuracy final, segundos, modelo)."""
    set_reproducibility(semilla)
    alumno = ALUMNOS[nombre]()
    t0 = time.time()
    accs = entrenar(alumno, train_loader, test_loader, epocas, LR, hacer_paso(alumno))
    return accs[-1], time.time() - t0, alumno


def correr(nombre, etiqueta, hacer_paso, train_loader, test_loader, epocas):
    """Una variante con todas las semillas. Devuelve (accs, tiempo medio, modelos)."""
    accs, tiempos, modelos = [], [], []
    for s in SEMILLAS:
        print(f"\n--- {nombre} · {etiqueta} · semilla {s} ---")
        acc, t, m = entrenar_alumno(nombre, s, hacer_paso, train_loader, test_loader, epocas)
        accs.append(acc)
        tiempos.append(t)
        modelos.append(m)
    return accs, float(np.mean(tiempos)), modelos


def fmt(valores):
    m, d = media_desvio(valores)
    return f"{100 * m:.2f} ± {100 * d:.2f} %"


def elegir_ejemplos(profesor_logits, X_test, y_test):
    """Primera Camisa bien clasificada con P(camisa) < 0.9, y la primera Zapatilla y Bolso."""
    prob = F.softmax(profesor_logits, dim=1)
    bien = prob.argmax(1) == y_test
    ejemplos = []
    for clase in (6, 7, 8):
        ok = bien & (y_test == clase)
        if clase == 6:
            ok = ok & (prob[:, 6] < 0.9)
        if not ok.any():
            raise ValueError(f"No hay ninguna imagen de {CLASES[clase]} que el profesor clasifique bien"
                             + (" con P(camisa) < 0.9." if clase == 6 else "."))
        i = int(torch.where(ok)[0][0])  # la primera imagen que cumple
        ejemplos.append(
            {
                "clase": clase,
                "nombre": CLASES[clase],
                "imagen": ((X_test[i, 0] * 0.5 + 0.5).clamp(0, 1)).tolist(),
                "logits_profesor": profesor_logits[i].tolist(),
            }
        )
    return ejemplos


def correlacion_fuera_diagonal(a: np.ndarray, b: np.ndarray) -> float:
    fuera = ~np.eye(10, dtype=bool)
    return float(np.corrcoef(a[fuera], b[fuera])[0, 1])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    set_reproducibility(42)
    print("=" * 70)
    print("Sección 12 — KD por salidas")
    print("=" * 70)

    train_loader, test_loader, X_train = datos_en_memoria(BATCH)
    X_test, y_test = test_loader.dataset.tensors

    # 1. Profesor y logits precalculados
    print("\n[1] Profesor y logits precalculados")
    profesor = obtener_profesor(train_loader, test_loader, EPOCHS_PROFESOR, LR)
    tiempo_entrenar = profesor.info["tiempo_entrenar_s"]
    acc_profesor = evaluate(profesor, test_loader, torch.device("cpu"))
    t0 = time.time()
    logits_prof = logits_de(profesor, X_train)
    tiempo_logits = time.time() - t0
    # count_parameters cuenta solo los entrenables y el profesor está congelado
    p_params, p_macs = sum(p.numel() for p in profesor.parameters()), count_macs(profesor)
    print(f"Profesor: acc {100 * acc_profesor:.2f} %  params {p_params:,}  MACs {p_macs:,}")
    print(f"Logits del train completo: {tiempo_logits:.1f} s")

    res = {
        "config": {
            "epocas": EPOCHS, "lr": LR, "T": T, "alpha": ALPHA, "semillas": SEMILLAS,
            "fraccion_pocos": FRACCION_POCOS, "epocas_pocos": EPOCHS_POCOS,
        },
        "profesor": {
            "params": p_params, "macs": p_macs, "acc": acc_profesor,
            "cargado": profesor.info["cargado"],
            "tiempo_entrenar_s": tiempo_entrenar, "tiempo_logits_s": tiempo_logits,
        },
        "alumnos": {}, "barrido_T": {}, "pocos_datos": {},
    }

    hacer_ce = paso_ce

    def hacer_kd(t):
        return lambda alumno: paso_kd(alumno, logits_prof, t, ALPHA)

    modelos_seed0 = {}

    # 2. Cada alumno sin y con KD
    print("\n[2] Cada alumno sin KD y con KD (T=%g, alpha=%g)" % (T, ALPHA))
    for nombre in ALUMNOS:
        sin, t_sin, mods_sin = correr(nombre, "sin KD", hacer_ce, train_loader, test_loader, EPOCHS)
        con, t_con, mods_con = correr(nombre, "con KD", hacer_kd(T), train_loader, test_loader, EPOCHS)
        res["alumnos"][nombre] = {
            "params": count_parameters(mods_sin[0]), "macs": count_macs(mods_sin[0]),
            "sin_kd": sin, "con_kd": con, "tiempo_s": {"sin_kd": t_sin, "con_kd": t_con},
        }
        modelos_seed0[nombre] = (mods_sin[0], mods_con[0])

    # 3. Barrido de temperatura
    print("\n[3] Barrido de temperatura")
    for nombre in ALUMNOS:
        res["barrido_T"][nombre] = {}
        for t in TEMPERATURAS:
            if t == T:
                accs = res["alumnos"][nombre]["con_kd"]
            else:
                accs, _, _ = correr(nombre, f"KD T={t}", hacer_kd(float(t)), train_loader, test_loader, EPOCHS)
            res["barrido_T"][nombre][str(t)] = accs

    # 4. Pocos datos
    print(f"\n[4] Pocos datos ({100 * FRACCION_POCOS:.0f} % del train, {EPOCHS_POCOS} épocas)")
    pocos_loader, _, _ = datos_en_memoria(BATCH, fraccion=FRACCION_POCOS)
    for nombre in ALUMNOS:
        sin, _, _ = correr(nombre, "pocos datos sin KD", hacer_ce, pocos_loader, test_loader, EPOCHS_POCOS)
        con, _, _ = correr(nombre, "pocos datos con KD", hacer_kd(T), pocos_loader, test_loader, EPOCHS_POCOS)
        res["pocos_datos"][nombre] = {"sin_kd": sin, "con_kd": con}

    # 5. Ejemplos y confusiones
    print("\n[5] Ejemplos y confusiones")
    res["ejemplos"] = elegir_ejemplos(logits_de(profesor, X_test), X_test, y_test)
    c_prof = confusiones(profesor, test_loader)
    c_sin = confusiones(modelos_seed0["mlp"][0], test_loader)
    c_con = confusiones(modelos_seed0["mlp"][1], test_loader)
    res["confusiones"] = {
        "profesor": c_prof.tolist(), "mlp_sin_kd": c_sin.tolist(), "mlp_con_kd": c_con.tolist(),
        "correlacion": {
            "sin_kd": correlacion_fuera_diagonal(c_prof, c_sin),
            "con_kd": correlacion_fuera_diagonal(c_prof, c_con),
        },
    }
    print(f"Correlación de confusiones con el profesor (semilla 0): "
          f"sin KD {res['confusiones']['correlacion']['sin_kd']:.3f}, "
          f"con KD {res['confusiones']['correlacion']['con_kd']:.3f}")

    # 6. Tabla final
    print("\n" + "=" * 70)
    print(f"RESUMEN (media ± desvío, {len(SEMILLAS)} semillas, accuracy de test)")
    print("=" * 70)
    print(f"Profesor: {100 * acc_profesor:.2f} %  ({p_params:,} params, {p_macs:,} MACs)")
    for nombre, r in res["alumnos"].items():
        print(f"\n{nombre}: {r['params']:,} params ({p_params / r['params']:.1f}x menos), "
              f"{r['macs']:,} MACs ({p_macs / r['macs']:.1f}x menos)")
        print(f"  sin KD: {fmt(r['sin_kd'])}   ({r['tiempo_s']['sin_kd']:.0f} s por entrenamiento)")
        print(f"  con KD: {fmt(r['con_kd'])}   ({r['tiempo_s']['con_kd']:.0f} s por entrenamiento)")
        print("  barrido de T: " + "  ".join(f"T={t}: {fmt(a)}" for t, a in res["barrido_T"][nombre].items()))
        pd = res["pocos_datos"][nombre]
        print(f"  pocos datos: sin KD {fmt(pd['sin_kd'])}  con KD {fmt(pd['con_kd'])}")
    t_prof = "desconocido" if tiempo_entrenar is None else f"{tiempo_entrenar:.0f} s"
    print(f"\nTiempo extra de KD: entrenar el profesor {t_prof} (una vez) y sus logits {tiempo_logits:.1f} s.")

    salida = OUTPUT_DIR / "kd_salidas.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    save_results(str(salida), res)
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
