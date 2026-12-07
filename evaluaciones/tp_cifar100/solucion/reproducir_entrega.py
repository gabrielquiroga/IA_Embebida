"""
Reproducción directa de los tres modelos entregados (bronce, plata y oro).

Entrena desde cero (200 épocas, seed=0, KD suave T=2.0, alpha=0.5 usando únicamente
`baseline_resnet56.pth` como profesor), valida en INT8 sobre `val[512:]` y evalúa
en CPU sobre `test` (10.000 imágenes) con `evaluar.py`.

No depende de checkpoints intermedios ni de `torchao` / `matplotlib`.

Uso (desde `evaluaciones/tp_cifar100/`):
    # Chequeo físico estático rápido en CPU sin GPU (~8 s):
    uv run python solucion/reproducir_entrega.py --solo-estatico

    # Reentrenar y evaluar en test únicamente el modelo que compite (~10 min en GPU):
    uv run python solucion/reproducir_entrega.py --modelos bronce

    # Reentrenar y evaluar en test los tres niveles entregados (~25-30 min en GPU):
    uv run python solucion/reproducir_entrega.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx
import torch

TP_DIR = Path(__file__).resolve().parents[1]
SOLUCION_DIR = Path(__file__).resolve().parent
ENTREGA_DIR = SOLUCION_DIR / "entrega"
sys.path.insert(0, str(TP_DIR))
sys.path.insert(0, str(SOLUCION_DIR))

import datos  # noqa: E402
import evaluar  # noqa: E402
import modelos  # noqa: E402
from paso01_diagnostico import (  # noqa: E402
    SALIDAS_DIR,
    imprimir_resumen_val,
    medir_estatico,
    validar_int8_en_val,
)
from paso02_pruning import entrenar_modelo, evaluar_torch  # noqa: E402
from paso04_arquitectura_plata import ESPACIO_TOPOLOGIAS, escalar_cfg_separable  # noqa: E402
from paso05_arquitectura_oro import ESCALON_ORO_62  # noqa: E402
from paso06b_refuerzo_hibrido import CANDIDATOS_HIBRIDOS  # noqa: E402
from paso06c_resnet_bronce import CFG_RESNET_CIFAR_BRONCE  # noqa: E402


def _construir_recetas() -> dict[str, dict]:
    return {
        "bronce": {
            "etiqueta_origen": "paso06c_scratch_resnet_cifar",
            "nivel_objetivo": "Bronce",
            "cfg": CFG_RESNET_CIFAR_BRONCE,
            "epocas": 200,
            "lr": 0.1,
            "wd": 5e-4,
            "bs": 128,
            "alpha_kd": 0.5,
            "T_kd": 2.0,
        },
        "plata": {
            "etiqueta_origen": "paso06b_hibrida_basic_plata",
            "nivel_objetivo": "Plata",
            "cfg": CANDIDATOS_HIBRIDOS["paso06b_hibrida_basic_plata"]["cfg"],
            "epocas": 200,
            "lr": 0.1,
            "wd": 2e-4,
            "bs": 128,
            "alpha_kd": 0.5,
            "T_kd": 2.0,
        },
        "oro": {
            "etiqueta_origen": "paso05_scratch_oro62_kd_suave",
            "nivel_objetivo": "Oro",
            "cfg": escalar_cfg_separable(ESPACIO_TOPOLOGIAS["dws_4x4_ancha"]["cfg"], *ESCALON_ORO_62),
            "epocas": 200,
            "lr": 0.1,
            "wd": 2e-4,
            "bs": 128,
            "alpha_kd": 0.5,
            "T_kd": 2.0,
        },
    }


def _perfilar_estatico(nivel: str, receta: dict, calib_rapida: list[torch.Tensor]) -> dict:
    modelo = modelos.construir(receta["cfg"])
    modelo.train()
    with torch.no_grad():
        modelo(torch.randn(8, 3, 32, 32))
    modelo.eval()

    est = medir_estatico(modelo)
    if est["errores"]:
        raise ValueError(f"Errores estáticos en {nivel}: {est['errores']}")

    with tempfile.TemporaryDirectory() as tmp:
        ruta_onnx = Path(tmp) / f"{nivel}.onnx"
        ruta_espdl = Path(tmp) / f"{nivel}.espdl"
        modelos.exportar_onnx(modelo, ruta_onnx)
        proto = evaluar.simplificar(onnx.load(str(ruta_onnx)))
        capas = sum(1 for n in proto.graph.node if n.op_type in ("Conv", "Gemm", "MatMul"))
        onnx.save(proto, str(ruta_onnx))
        with evaluar.silencio(True):
            evaluar.cuantizar(ruta_onnx, ruta_espdl, calib_rapida, device="cpu")
        pesos_bytes = ruta_espdl.stat().st_size

    niveles_fisicos = [
        niv_nombre
        for niv_nombre, pmax, amax, mmax, _ in evaluar.NIVELES
        if pesos_bytes <= pmax and est["pico_activaciones_bytes"] <= amax and est["macs"] <= mmax
    ]
    perfil = {
        "nivel": nivel,
        "etiqueta_origen": receta["etiqueta_origen"],
        "nivel_objetivo": receta["nivel_objetivo"],
        "capas_con_peso": capas,
        "parametros": est["parametros"],
        "pesos_bytes": pesos_bytes,
        "pico_activaciones_bytes": est["pico_activaciones_bytes"],
        "pico_en": est["pico_en"],
        "macs": est["macs"],
        "niveles_fisicos": niveles_fisicos,
    }
    perfil["score_est"] = round(evaluar.score(perfil), 6)

    if receta["nivel_objetivo"] not in niveles_fisicos:
        raise RuntimeError(
            f"{nivel} ({receta['etiqueta_origen']}) no cumple cotas físicas de "
            f"{receta['nivel_objetivo']}: {perfil}"
        )

    ref_json = ENTREGA_DIR / f"{nivel}.json"
    if ref_json.exists():
        ref = json.loads(ref_json.read_text(encoding="utf-8"))
        for campo in ("parametros", "macs", "pico_activaciones_bytes"):
            if perfil[campo] != ref[campo]:
                raise RuntimeError(
                    f"Discrepancia en {nivel}.{campo}: reproducido={perfil[campo]} vs entrega={ref[campo]}"
                )
        perfil["coincide_entrega_json"] = True
    else:
        perfil["coincide_entrega_json"] = None

    return perfil


def main() -> int:
    evaluar.fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--modelos",
        nargs="+",
        default=["bronce", "plata", "oro"],
        choices=["bronce", "plata", "oro"],
        help="Subconjunto de modelos a reproducir (default: bronce plata oro).",
    )
    ap.add_argument(
        "--destino",
        type=Path,
        default=SALIDAS_DIR / "reproduccion",
        help="Carpeta de salida (default: solucion/salidas/reproduccion/).",
    )
    ap.add_argument("--solo-estatico", action="store_true", help="Verifica topología y cotas sin entrenar.")
    ap.add_argument("--sin-test", action="store_true", help="No invoca evaluar.py sobre test tras validar en val.")
    ap.add_argument("--epocas", type=int, default=None, help="Sobrescribe las 200 épocas por receta (solo pruebas).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device-val", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    recetas = _construir_recetas()
    torch.manual_seed(args.seed)
    calib_rapida = [torch.randn(32, 3, 32, 32), torch.randn(32, 3, 32, 32)]
    perfiles = [_perfilar_estatico(niv, recetas[niv], calib_rapida) for niv in args.modelos]

    print("\n=== Chequeo físico de modelos reproducibles (vs solucion/entrega/*.json) ===")
    print(
        f"{'Nivel':<8} | {'Origen':<30} | {'Capas':>5} | {'Paráms':>7} | "
        f"{'.espdl':>18} | {'RAM':>8} | {'MACs':>7} | {'Score':>7} | {'Match JSON'}"
    )
    print("-" * 118)
    for p in perfiles:
        espdl_s = f"{evaluar.kb(p['pesos_bytes'])} ({p['pesos_bytes']:,}B)"
        match_s = "OK" if p["coincide_entrega_json"] else ("N/D" if p["coincide_entrega_json"] is None else "ERROR")
        print(
            f"{p['nivel']:<8} | {p['etiqueta_origen']:<30} | {p['capas_con_peso']:>5d} | "
            f"{p['parametros']:>7,d} | {espdl_s:>18} | {evaluar.kb(p['pico_activaciones_bytes']):>8} | "
            f"{p['macs'] / 1e6:>5.2f} M | {p['score_est']:>7.4f} | {match_s}"
        )

    if args.solo_estatico:
        return 0

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDispositivo de entrenamiento: {dev}")

    d = datos.cargar_splits()
    xtr = datos.normalizar(d["train"][0].to(dev))
    ytr = d["train"][1].to(dev)
    xva_eval = datos.normalizar(d["val"][0][evaluar.N_CALIB:].to(dev))
    yva_eval = d["val"][1][evaluar.N_CALIB:].to(dev)

    ck_r56 = torch.load(TP_DIR / "baseline_resnet56.pth", map_location=dev)
    teacher_r56 = modelos.construir(ck_r56["cfg"]).to(dev)
    teacher_r56.load_state_dict(ck_r56["state_dict"])
    teacher_r56.eval()
    acc_r56 = evaluar_torch(teacher_r56, xva_eval, yva_eval)
    print(f"Profesor KD (baseline_resnet56.pth): val[512:] float = {100 * acc_r56:.2f}%")

    args.destino.mkdir(parents=True, exist_ok=True)
    resumen: dict[str, dict] = {}

    for idx, niv in enumerate(args.modelos, start=1):
        receta = recetas[niv]
        epocas = args.epocas if args.epocas is not None else receta["epocas"]
        print(
            f"\n=== [{idx}/{len(args.modelos)}] Reproduciendo {niv}.onnx ({receta['etiqueta_origen']}) | "
            f"{epocas} ep, lr={receta['lr']}, wd={receta['wd']}, KD(alpha={receta['alpha_kd']}, T={receta['T_kd']}) ==="
        )
        torch.manual_seed(args.seed)
        modelo = modelos.construir(receta["cfg"])
        mejor_sd, mejor_val, _ = entrenar_modelo(
            modelo=modelo,
            xtr=xtr,
            ytr=ytr,
            xva=xva_eval,
            yva=yva_eval,
            epocas=epocas,
            lr=receta["lr"],
            wd=receta["wd"],
            bs=receta["bs"],
            teacher=teacher_r56,
            alpha=receta["alpha_kd"],
            T=receta["T_kd"],
            prefijo=f"repro_{niv}",
        )

        mod_limpio = modelos.construir(receta["cfg"])
        mod_limpio.load_state_dict(mejor_sd)
        ruta_pth = args.destino / f"{niv}.pth"
        ruta_onnx = args.destino / f"{niv}.onnx"
        torch.save(
            {
                "nivel": niv,
                "etiqueta_origen": receta["etiqueta_origen"],
                "cfg": receta["cfg"],
                "state_dict": mod_limpio.state_dict(),
            },
            ruta_pth,
        )
        modelos.exportar_onnx(mod_limpio, ruta_onnx)

        res_val = validar_int8_en_val(ruta_onnx, device=args.device_val)
        res_val["mejor_val_float_train"] = round(mejor_val, 6)
        imprimir_resumen_val(res_val)

        entrada = {"val": res_val, "test": None}
        if not args.sin_test:
            ruta_json = args.destino / f"{niv}.json"
            cmd = [
                sys.executable,
                str(TP_DIR / "evaluar.py"),
                str(ruta_onnx),
                "--device",
                "cpu",
                "--json",
                str(ruta_json),
            ]
            subprocess.run(cmd, cwd=str(TP_DIR), check=True)
            entrada["test"] = json.loads(ruta_json.read_text(encoding="utf-8"))
        resumen[niv] = entrada

    if not args.sin_test:
        print("\n=== Comparativa en CPU sobre test (reproducido vs entrega oficial) ===")
        print(
            f"{'Nivel':<8} | {'INT8 repro':>10} | {'INT8 entrega':>12} | {'Delta':>8} | "
            f"{'.espdl':>9} | {'RAM':>7} | {'MACs':>7} | {'Score':>7} | {'Niveles':<10} | {'Compite'}"
        )
        print("-" * 112)
        for niv in args.modelos:
            t = resumen[niv]["test"]
            ref_json = ENTREGA_DIR / f"{niv}.json"
            if ref_json.exists():
                ref = json.loads(ref_json.read_text(encoding="utf-8"))
                ref_s = f"{100 * ref['acc_int8']:>10.2f}%"
                delta_s = f"{100 * (t['acc_int8'] - ref['acc_int8']):>+6.2f}pt"
            else:
                ref_s, delta_s = "N/D", "N/D"
            nivs = ", ".join(t.get("niveles") or []) or "ninguno"
            comp = "sí" if t.get("compite") else "no"
            print(
                f"{niv:<8} | {100 * t['acc_int8']:>9.2f}% | {ref_s:>12} | {delta_s:>8} | "
                f"{evaluar.kb(t['pesos_bytes']):>9} | {evaluar.kb(t['pico_activaciones_bytes']):>7} | "
                f"{t['macs'] / 1e6:>5.2f}M | {t['score']:>7.4f} | {nivs:<10} | {comp}"
            )

    ruta_resumen = args.destino / "resumen_reproduccion.json"
    ruta_resumen.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen guardado en: {ruta_resumen}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
