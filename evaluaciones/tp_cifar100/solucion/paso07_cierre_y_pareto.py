"""
Paso 7 — Evaluación Oficial en CPU (test), Selección Cerrada en val y Frontera de Pareto.

Flujo estricto (sin fuga de datos hacia test):
  1. Lee solucion/salidas/historial.json (métricas exclusivas en val[512:]) y fija
     los 3 campeones de entrega (Bronce, Plata, Oro) ANTES de evaluar en test.
  2. Copia los 3 ganadores a solucion/entrega/{bronce,plata,oro}.onnx.
  3. Corre el evaluador oficial `evaluar.py` en CPU (--device cpu) por única vez sobre:
       - Los 3 modelos oficiales de entrega -> entrega/{bronce,plata,oro}.json
       - Los 16 hitos clave de todo el TP     -> salidas/eval_test/<etiqueta>.json
     (reutilizando automáticamente el resultado cuando la etiqueta coincide con una entrega).
  4. Calcula la frontera de Pareto (pareto_front de ejemplos/nas/script03.py) y genera
     frontera_pareto.png (comparando val[512:] vs test oficial CPU) en salidas/ y entrega/.
  5. Respalda toda la carpeta entrega/ en salidas/entrega_respaldo/ (persistente en Drive).

Uso:
    # Verificación previa rápida sin tocar test (< 3 s):
    PYTHONHASHSEED=0 uv run python solucion/paso07_cierre_y_pareto.py --solo-verificar

    # Corrida oficial completa en CPU (~8-12 min para los 16 hitos; con matplotlib instalado):
    uv pip install --python .venv/bin/python -q "matplotlib>=3.7.0"
    PYTHONHASHSEED=0 uv run --no-sync python solucion/paso07_cierre_y_pareto.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TP_DIR = Path(__file__).resolve().parents[1]
SOLUCION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TP_DIR))
sys.path.insert(0, str(SOLUCION_DIR))

import evaluar  # noqa: E402
from paso01_diagnostico import HISTORIAL_JSON, SALIDAS_DIR  # noqa: E402

ENTREGA_DIR = SOLUCION_DIR / "entrega"
EVAL_TEST_DIR = SALIDAS_DIR / "eval_test"
ESPDL_ENTREGA_DIR = SALIDAS_DIR / "espdl_entrega"
RESPALDO_DIR = SALIDAS_DIR / "entrega_respaldo"

# 22 hitos representativos de toda la trayectoria experimental (de Baseline a Paso 6c)
HITOS_TEST: list[tuple[str, str, Path]] = [
    ("baseline_resnet56", "Baseline ResNet-56", TP_DIR / "baseline_resnet56.onnx"),
    ("paso02_poda_directa", "Poda directa (Paso 2)", SALIDAS_DIR / "paso02_poda_directa.onnx"),
    ("paso03_resnet_bronce", "ResNet iter. Bronce (Paso 3)", SALIDAS_DIR / "paso03_resnet_bronce.onnx"),
    ("paso03_resnet_plata", "ResNet iter. Plata (Paso 3)", SALIDAS_DIR / "paso03_resnet_plata.onnx"),
    ("paso04_semilla", "DWS semilla 1.35x (Paso 4)", SALIDAS_DIR / "paso04_semilla.onnx"),
    ("paso04_iter1_bronce", "DWS iter1 1.15x (Paso 4)", SALIDAS_DIR / "paso04_iter1_bronce.onnx"),
    ("paso04_iter2_plata", "DWS iter2 1.00x CE (Paso 4)", SALIDAS_DIR / "paso04_iter2_plata.onnx"),
    ("paso04_iter2_plata_kd_r56", "DWS 1.00x KD suave (Paso 4)", SALIDAS_DIR / "paso04_iter2_plata_kd_r56.onnx"),
    ("paso04_iter3_comp_a", "DWS iter3 0.85x (Paso 4)", SALIDAS_DIR / "paso04_iter3_comp_a.onnx"),
    ("paso04_iter4_comp_b", "DWS iter4 0.72x (Paso 4)", SALIDAS_DIR / "paso04_iter4_comp_b.onnx"),
    ("paso05_poda_oro62_kd_r56_suave", "Oro 0.62x podado+KD (Paso 5)", SALIDAS_DIR / "paso05_poda_oro62_kd_r56_suave.onnx"),
    ("paso05_poda_oro55_extremo", "Oro 0.55x extremo (Paso 5)", SALIDAS_DIR / "paso05_poda_oro55_extremo.onnx"),
    ("paso05_scratch_oro62_kd_suave", "Oro 0.62x scratch+KD (Paso 5)", SALIDAS_DIR / "paso05_scratch_oro62_kd_suave.onnx"),
    ("paso06_plata_qat", "DWS 1.00x QAT (Paso 6)", SALIDAS_DIR / "paso06_plata_qat.onnx"),
    ("paso06b_hibrida_basic_plata", "Híbrida DWS+Basic Plata (6b)", SALIDAS_DIR / "paso06b_hibrida_basic_plata.onnx"),
    ("paso06b_hibrida_basic_bronce", "Híbrida DWS+Basic Bronce (6b)", SALIDAS_DIR / "paso06b_hibrida_basic_bronce.onnx"),
    ("paso06c_poda_r56_e1", "ResNet poda e1 (14,30,56)x7 (6c)", SALIDAS_DIR / "paso06c_poda_r56_e1.onnx"),
    ("paso06c_poda_r56_e2", "ResNet poda e2 (12,26,48)x5 (6c)", SALIDAS_DIR / "paso06c_poda_r56_e2.onnx"),
    ("paso06c_poda_r56_e3", "ResNet poda e3 (11,24,44)x4 (6c)", SALIDAS_DIR / "paso06c_poda_r56_e3.onnx"),
    ("paso06c_poda_resnet_bronce", "ResNet poda Bronce KD suave (6c)", SALIDAS_DIR / "paso06c_poda_resnet_bronce.onnx"),
    ("paso06c_scratch_resnet_s2", "ResNet S2 16 capas Bronce (6c)", SALIDAS_DIR / "paso06c_scratch_resnet_s2.onnx"),
    ("paso06c_scratch_resnet_cifar", "ResNet (10,22,40)x3 Bronce (6c)", SALIDAS_DIR / "paso06c_scratch_resnet_cifar.onnx"),
]


# ---------------------------------------------------------------------------
# 1. Frente de Pareto (idéntico a ejemplos/nas/script03.py) y clasificación
# ---------------------------------------------------------------------------

def pareto_front(accs: list[float], scores: list[float]) -> list[int]:
    """Índices de los puntos Pareto-óptimos (maximizar accuracy INT8, minimizar score)."""
    n = len(accs)
    dominado = [False] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if accs[j] >= accs[i] and scores[j] <= scores[i]:
                if accs[j] > accs[i] or scores[j] < scores[i]:
                    dominado[i] = True
                    break
    return [i for i in range(n) if not dominado[i]]


def clasificar_familia(etiqueta: str) -> str:
    if etiqueta == "baseline_resnet56" or etiqueta.startswith(("paso02_", "paso03_", "paso06c_")):
        return "ResNet podada"
    if etiqueta.startswith("paso04_"):
        return "DWS (NAS / Semilla / Poda)"
    if etiqueta.startswith("paso05_"):
        return "Oro (0.62x / 0.55x)"
    if etiqueta.startswith("paso06_"):
        return "Mitigación INT8 (ReLU6 / QAT / InvRes)"
    if etiqueta.startswith("paso06b_"):
        return "Híbrida DWS + Basic"
    return "Otros"


def seleccionar_ganadores_en_val(historial: list[dict]) -> dict[str, dict]:
    """
    Elige exactamente 1 modelo por nivel (Bronce, Plata, Oro) usando ÚNICAMENTE
    las métricas en val[512:] registradas en historial.json antes de tocar test.
    Criterio: mayor acc_int8 cumpliendo la fila del nivel, desempatando por menor score.
    """
    ganadores: dict[str, dict] = {}
    for nivel in ("Bronce", "Plata", "Oro"):
        cands = [item for item in historial if nivel in item.get("niveles_en_val", [])]
        if not cands:
            raise RuntimeError(f"No hay ningún candidato que cumpla {nivel} en val[512:] dentro de {HISTORIAL_JSON}.")
        elegido = max(cands, key=lambda x: (x["acc_int8"], -x["score"]))
        ganadores[nivel] = elegido
    return ganadores


# ---------------------------------------------------------------------------
# 2. Invocación oficial de evaluar.py en CPU
# ---------------------------------------------------------------------------

def ruta_onnx_por_etiqueta(etiqueta: str) -> Path:
    if etiqueta == "baseline_resnet56":
        return TP_DIR / "baseline_resnet56.onnx"
    return SALIDAS_DIR / f"{etiqueta}.onnx"


def ejecutar_evaluar_oficial(
    ruta_onnx: Path,
    ruta_json: Path,
    ruta_espdl: Path,
    reusar: bool = False,
    origen_esperado: str | None = None,
) -> dict:
    """Ejecuta `evaluar.py` en CPU (modo oficial sobre las 10 000 imágenes de test)."""
    if reusar and ruta_json.exists() and ruta_espdl.exists():
        prev = json.loads(ruta_json.read_text(encoding="utf-8"))
        if origen_esperado is None or prev.get("etiqueta_origen") == origen_esperado:
            print(f"  [reuso parcial] {ruta_json.name}")
            return prev
        print(f"  [re-evaluando {ruta_json.name}: origen cambió a {origen_esperado}]")

    ruta_json.parent.mkdir(parents=True, exist_ok=True)
    ruta_espdl.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    cmd = [
        sys.executable,
        str(TP_DIR / "evaluar.py"),
        str(ruta_onnx),
        "--device",
        "cpu",
        "--json",
        str(ruta_json),
        "--espdl",
        str(ruta_espdl),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(TP_DIR), env=env, text=True)
    if proc.returncode != 0 or not ruta_json.exists():
        raise RuntimeError(f"Falló evaluar.py sobre {ruta_onnx} (rc={proc.returncode})")
    res = json.loads(ruta_json.read_text(encoding="utf-8"))
    res["tiempo_eval_seg"] = round(time.time() - t0, 1)
    ruta_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# 3. Gráfico de Frontera de Pareto (val[512:] vs test oficial CPU)
# ---------------------------------------------------------------------------

COLORES_FAMILIA = {
    "ResNet podada": "#636EFA",
    "DWS (NAS / Semilla / Poda)": "#00CC96",
    "Oro (0.62x / 0.55x)": "#FFA15A",
    "Mitigación INT8 (ReLU6 / QAT / InvRes)": "#AB63FA",
    "Híbrida DWS + Basic": "#EF553B",
}


def _dibujar_con_matplotlib(
    val_items: list[dict],
    test_items: list[dict],
    entregas_por_etiqueta: dict[str, list[str]],
    rutas_salida: list[Path],
) -> None:
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#CCCCCC", "axes.linewidth": 0.8})
    fig, (ax_val, ax_test) = plt.subplots(1, 2, figsize=(15.5, 6.4), sharey=True)

    panels = [
        (ax_val, val_items, f"Desarrollo en val[512:] ({len(val_items)} modelos, CPU)"),
        (ax_test, test_items, f"Evaluación oficial en test ({len(test_items)} hitos, evaluar.py CPU)"),
    ]

    for ax, items, titulo in panels:
        ax.set_xscale("log")
        ax.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.55)

        # Umbrales mínimos de accuracy por nivel
        for y_umbral, col, txt in [
            (63.0, "#8B4513", "Bronce / Compite ≥ 63 %"),
            (62.0, "#5F6A6A", "Plata ≥ 62 %"),
            (52.0, "#B7950B", "Oro ≥ 52 %"),
        ]:
            ax.axhline(y_umbral, color=col, linestyle="--", linewidth=1.0, alpha=0.75)
            ax.text(0.029, y_umbral + 0.35, txt, fontsize=7.5, color=col, alpha=0.9)

        # Puntos agrupados por familia
        familias_vistas: set[str] = set()
        for it in items:
            fam = clasificar_familia(it["etiqueta"])
            lbl = fam if fam not in familias_vistas else None
            familias_vistas.add(fam)
            es_entrega = it["etiqueta"] in entregas_por_etiqueta
            ax.scatter(
                it["score"],
                100.0 * it["acc_int8"],
                color=COLORES_FAMILIA.get(fam, "#555555"),
                s=130 if es_entrega else 55,
                marker="*" if es_entrega else "o",
                edgecolors="black" if es_entrega else "white",
                linewidths=1.0 if es_entrega else 0.5,
                zorder=5 if es_entrega else 3,
                label=lbl,
            )

        # Frontera de Pareto (escalonada: where="post" porque X se minimiza y Y se maximiza)
        accs = [100.0 * it["acc_int8"] for it in items]
        scores = [it["score"] for it in items]
        idx_pf = pareto_front(accs, scores)
        pf = sorted([items[i] for i in idx_pf], key=lambda x: (x["score"], x["acc_int8"]))
        pf_x = [p["score"] for p in pf]
        pf_y = [100.0 * p["acc_int8"] for p in pf]
        if pf_x:
            pf_x = [pf_x[0], *pf_x, 1.35]   # 1.35 coincide con ax.set_xlim(..., 1.35)
            pf_y = [50.0, *pf_y, pf_y[-1]]   # 50.0 coincide con ax.set_ylim(50.0, ...)
        ax.step(
            pf_x,
            pf_y,
            where="post",
            color="#222222",
            linewidth=1.8,
            alpha=0.85,
            zorder=4,
            label="Frente de Pareto",
        )

        # Anotar los puntos de entrega y puntos clave del frente
        anotados = set(entregas_por_etiqueta.keys()) | {"baseline_resnet56", "paso05_poda_oro55_extremo"}
        offsets = {
            "paso05_poda_oro55_extremo": (4, -12),
            "paso05_scratch_oro62_kd_suave": (6, 5),
            "paso06b_hibrida_basic_plata": (-40, -14),
            "paso06b_hibrida_basic_bronce": (6, 6),
            "paso06c_scratch_resnet_cifar": (6, 6),
            "paso06_plata_qat": (6, -11),
            "baseline_resnet56": (-75, -13),
        }
        for it in items:
            et = it["etiqueta"]
            if et not in anotados:
                continue
            tag = ", ".join(entregas_por_etiqueta[et]) if et in entregas_por_etiqueta else (
                "Baseline" if et == "baseline_resnet56" else "Oro 0.55x"
            )
            dx, dy = offsets.get(et, (6, 5))
            ax.annotate(
                f"{tag}\n({100 * it['acc_int8']:.2f}%, {it['score']:.4f})",
                xy=(it["score"], 100.0 * it["acc_int8"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.3,
                fontweight="bold" if et in entregas_por_etiqueta else "normal",
                color="#111111",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#CCCCCC", "alpha": 0.85},
            )

        ax.set_title(titulo, fontsize=10.5, pad=8)
        ax.set_xlabel("Score de compresión (menor es mejor, escala log)", fontsize=9.5)
        ax.set_xlim(0.026, 1.35)
        ax.set_ylim(50.0, 75.5)

    ax_val.set_ylabel("Accuracy INT8 simulada (%)", fontsize=9.5)
    handles, labels = ax_test.get_legend_handles_labels()
    handles.append(
        Line2D([0], [0], marker="*", color="w", label="Entrega oficial (Bronce/Plata/Oro)",
               markerfacecolor="#FFD700", markeredgecolor="black", markersize=12)
    )
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, fontsize=8.2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Frontera de Pareto — Compresión CIFAR-100 en ESP32-S3 (val[512:] vs test oficial CPU)", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])

    for ruta in rutas_salida:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _dibujar_con_pillow(
    val_items: list[dict],
    test_items: list[dict],
    rutas_salida: list[Path],
) -> None:
    """Fallback minimalista con Pillow por si matplotlib no estuviera instalado."""
    import math
    from PIL import Image, ImageDraw

    w, h = 1400, 620
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    draw.text((24, 14), "Frontera de Pareto (fallback Pillow; instalar matplotlib para grafico completo)", fill="black")

    for panel_idx, (items, x0, titulo) in enumerate([
        (val_items, 60, "val[512:] (desarrollo)"),
        (test_items, 740, "test oficial CPU (evaluar.py)"),
    ]):
        pw, ph, y0 = 600, 480, 70
        draw.rectangle([x0, y0, x0 + pw, y0 + ph], outline="#888888", width=2)
        draw.text((x0 + 10, y0 - 22), titulo, fill="black")
        for it in items:
            lx = (math.log10(max(it["score"], 0.025)) - math.log10(0.025)) / (math.log10(1.2) - math.log10(0.025))
            ly = (100.0 * it["acc_int8"] - 50.0) / 25.0
            px = int(x0 + max(0.0, min(1.0, lx)) * pw)
            py = int(y0 + ph - max(0.0, min(1.0, ly)) * ph)
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill="#1f77b4", outline="black")

    for ruta in rutas_salida:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        img.save(ruta)


def generar_grafico_pareto(
    val_items: list[dict],
    test_items: list[dict],
    entregas_por_etiqueta: dict[str, list[str]],
    rutas_salida: list[Path],
) -> str:
    try:
        _dibujar_con_matplotlib(val_items, test_items, entregas_por_etiqueta, rutas_salida)
        return "matplotlib"
    except ModuleNotFoundError:
        _dibujar_con_pillow(val_items, test_items, rutas_salida)
        return "pillow-fallback"


# ---------------------------------------------------------------------------
# 4. Flujo principal del Paso 7
# ---------------------------------------------------------------------------

def main() -> int:
    evaluar.fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo-verificar", action="store_true", help="Verifica historial y ONNX requeridos sin evaluar test.")
    ap.add_argument("--reusar-parcial", action="store_true", help="Reutiliza JSONs ya generados en salidas/eval_test/ y entrega/.")
    args = ap.parse_args()

    if not HISTORIAL_JSON.exists():
        raise FileNotFoundError(f"No se encontró {HISTORIAL_JSON}")

    historial: list[dict] = json.loads(HISTORIAL_JSON.read_text(encoding="utf-8"))
    ganadores_val = seleccionar_ganadores_en_val(historial)

    print(f"\n=== Selección cerrada exclusivamente con val[512:] ({len(historial)} modelos registrados) ===")
    entregas_por_etiqueta: dict[str, list[str]] = {}
    rutas_entrega: dict[str, Path] = {}
    for niv in ("Bronce", "Plata", "Oro"):
        g = ganadores_val[niv]
        et = g["etiqueta"]
        src_onnx = ruta_onnx_por_etiqueta(et)
        if not src_onnx.exists():
            raise FileNotFoundError(f"Falta ONNX del campeón {niv}: {src_onnx}")
        dst_onnx = ENTREGA_DIR / f"{niv.lower()}.onnx"
        rutas_entrega[niv] = src_onnx
        entregas_por_etiqueta.setdefault(et, []).append(niv)
        print(
            f"  {niv:<6} -> {et:<30} | val INT8={100 * g['acc_int8']:.2f}% | "
            f".espdl={evaluar.kb(g['pesos_bytes'])} | RAM={evaluar.kb(g['pico_activaciones_bytes'])} | "
            f"MACs={g['macs'] / 1e6:.2f}M | Score={g['score']:.4f} | dst={dst_onnx.name}"
        )

    # Verificar que los 16 hitos existan antes de arrancar las corridas oficiales en CPU
    faltantes = [et for et, _, p in HITOS_TEST if not p.exists()]
    if faltantes:
        raise FileNotFoundError(f"Faltan archivos ONNX para hitos de Pareto: {faltantes}")
    print(f"\nHitos listos para evaluación en test CPU: {len(HITOS_TEST)}/{len(HITOS_TEST)} archivos ONNX verificados.")

    if args.solo_verificar:
        return 0

    # Copiar primero los 3 modelos de entrega (congelados antes de ver test)
    ENTREGA_DIR.mkdir(parents=True, exist_ok=True)
    for niv, src_onnx in rutas_entrega.items():
        shutil.copy2(src_onnx, ENTREGA_DIR / f"{niv.lower()}.onnx")

    # 1. Evaluación oficial de los 3 modelos de entrega
    print("\n=== Evaluación oficial en CPU (test, 10 000 imágenes) — Artefactos de entrega ===")
    resultados_entrega: dict[str, dict] = {}
    resultados_por_etiqueta: dict[str, dict] = {}

    for niv in ("Bronce", "Plata", "Oro"):
        et_gan = ganadores_val[niv]["etiqueta"]
        onnx_ent = ENTREGA_DIR / f"{niv.lower()}.onnx"
        json_ent = ENTREGA_DIR / f"{niv.lower()}.json"
        espdl_ent = ESPDL_ENTREGA_DIR / f"{niv.lower()}.espdl"
        print(f"\n>>> Evaluando entrega/{onnx_ent.name} (origen: {et_gan})...")
        r_test = ejecutar_evaluar_oficial(
            onnx_ent, json_ent, espdl_ent, reusar=args.reusar_parcial, origen_esperado=et_gan
        )
        r_test["etiqueta_origen"] = et_gan
        r_test["nivel_objetivo"] = niv
        json_ent.write_text(json.dumps(r_test, indent=2, ensure_ascii=False), encoding="utf-8")
        resultados_entrega[niv] = r_test
        resultados_por_etiqueta[et_gan] = r_test

    # 2. Evaluación oficial de los 16 hitos para la frontera de Pareto
    print("\n=== Evaluación oficial en CPU (test, 10 000 imágenes) — Hitos de Pareto ===")
    resultados_hitos: list[dict] = []
    for idx, (et, desc, ruta_onnx) in enumerate(HITOS_TEST, start=1):
        json_h = EVAL_TEST_DIR / f"{et}.json"
        espdl_h = EVAL_TEST_DIR / f"{et}.espdl"
        if et in resultados_por_etiqueta:
            print(f"[{idx:2d}/{len(HITOS_TEST)}] Reutilizando evaluación oficial de {et} (ya corrida en entrega)")
            r_h = dict(resultados_por_etiqueta[et])
            json_h.parent.mkdir(parents=True, exist_ok=True)
            json_h.write_text(json.dumps(r_h, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            print(f"[{idx:2d}/{len(HITOS_TEST)}] Evaluando {et}...")
            r_h = ejecutar_evaluar_oficial(ruta_onnx, json_h, espdl_h, reusar=args.reusar_parcial)
        r_h["etiqueta"] = et
        r_h["descripcion"] = desc
        resultados_hitos.append(r_h)

    # 3. Calcular frente de Pareto oficial en test y generar frontera_pareto.png
    idx_pf_test = set(
        pareto_front(
            [r["acc_int8"] for r in resultados_hitos],
            [r["score"] for r in resultados_hitos],
        )
    )
    for i, r in enumerate(resultados_hitos):
        r["en_pareto_test"] = i in idx_pf_test

    rutas_png = [SALIDAS_DIR / "frontera_pareto.png", ENTREGA_DIR / "frontera_pareto.png"]
    motor_plot = generar_grafico_pareto(historial, resultados_hitos, entregas_por_etiqueta, rutas_png)
    print(f"\nGráfico de Pareto ({motor_plot}) guardado en: {', '.join(str(p) for p in rutas_png)}")

    # 4. Guardar resumen oficial y respaldar toda la carpeta entrega/ en Google Drive
    resumen_json = {
        "entregas_oficiales": {
            niv: {
                "etiqueta_origen": resultados_entrega[niv]["etiqueta_origen"],
                "val_acc_int8": ganadores_val[niv]["acc_int8"],
                **resultados_entrega[niv],
            }
            for niv in ("Bronce", "Plata", "Oro")
        },
        "hitos_test": resultados_hitos,
    }
    (ENTREGA_DIR / "resumen_test_oficial.json").write_text(
        json.dumps(resumen_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    RESPALDO_DIR.mkdir(parents=True, exist_ok=True)
    for archivo in ENTREGA_DIR.iterdir():
        if archivo.is_file():
            shutil.copy2(archivo, RESPALDO_DIR / archivo.name)
    print(f"Respaldo persistente de entrega/ guardado en: {RESPALDO_DIR}")

    # 5. Tablas finales por consola
    print("\n" + "=" * 124)
    print("ENTREGA OFICIAL EN CPU (test, 10 000 imágenes — evaluar.py)")
    print(
        f"{'Archivo':<12} | {'Origen':<28} | {'val INT8':>8} | {'test Float':>10} | {'test INT8':>9} | "
        f"{'.espdl':>18} | {'RAM':>7} | {'MACs':>7} | {'Niveles':<14} | {'Compite':<7} | {'Score':>6}"
    )
    print("-" * 124)
    for niv in ("Bronce", "Plata", "Oro"):
        r = resultados_entrega[niv]
        gv = ganadores_val[niv]
        espdl_s = f"{evaluar.kb(r['pesos_bytes'])} ({r['pesos_bytes']:,}B)"
        nivs_s = ", ".join(r.get("niveles", [])) or "ninguno"
        comp_s = "sí" if r.get("compite") else "no"
        print(
            f"{niv.lower() + '.onnx':<12} | {gv['etiqueta']:<28} | {100 * gv['acc_int8']:>7.2f}% | "
            f"{100 * r['acc_float']:>9.2f}% | {100 * r['acc_int8']:>8.2f}% | {espdl_s:>18} | "
            f"{evaluar.kb(r['pico_activaciones_bytes']):>7} | {r['macs'] / 1e6:>5.2f}M | "
            f"{nivs_s:<14} | {comp_s:<7} | {r['score']:>6.4f}"
        )
    print("=" * 124)

    print("\n" + "=" * 124)
    print("HITOS EN TEST OFICIAL (CPU) — FRONTERA DE PARETO")
    print(
        f"{'Etiqueta':<30} | {'Paráms':>8} | {'.espdl':>18} | {'RAM':>7} | {'MACs':>7} | "
        f"{'Float':>6} | {'INT8':>6} | {'Niveles (test)':<14} | {'Score':>6} | {'Pareto'}"
    )
    print("-" * 124)
    for r in resultados_hitos:
        espdl_s = f"{evaluar.kb(r['pesos_bytes'])} ({r['pesos_bytes']:,}B)"
        nivs_s = ", ".join(r.get("niveles", [])) or "ninguno"
        pf_s = "★ SI" if r["en_pareto_test"] else "no"
        print(
            f"{r['etiqueta']:<30} | {r['parametros']:>8,d} | {espdl_s:>18} | "
            f"{evaluar.kb(r['pico_activaciones_bytes']):>7} | {r['macs'] / 1e6:>5.2f}M | "
            f"{100 * r['acc_float']:>5.2f}% | {100 * r['acc_int8']:>5.2f}% | "
            f"{nivs_s:<14} | {r['score']:>6.4f} | {pf_s}"
        )
    print("=" * 124)
    return 0


if __name__ == "__main__":
    sys.exit(main())