"""
Paso 6b — Refuerzo Híbrido DWS + Basic (atajos residuales tolerantes a PTQ per-tensor).

Combina el frente DWS en 16x16 (pico RAM 20-21 KB <= 24 KB) con bloques residuales Basic
de convolución densa (groups=1 + ReLU post-suma, caída PTQ < 1 pt en esp-ppq) entrenados
200 épocas con KD suave (T=2.0, alpha=0.5, baseline_resnet56.pth):
  1. paso06b_hibrida_basic_comp   :  89.0 KB .espdl | 20.0 KB RAM |  4.66 M MACs | score=0.0654 (Plata + Comp)
  2. paso06b_hibrida_basic_plata  : 118.5 KB .espdl | 20.0 KB RAM |  6.38 M MACs | score=0.0878 (Plata + Bronce)
  3. paso06b_hibrida_basic_bronce : 148.8 KB .espdl | 21.0 KB RAM | 10.66 M MACs | score=0.1208 (Bronce holgado)

Uso:
    # Verificación física rápida en WSL o Colab (< 10 s):
    PYTHONHASHSEED=0 uv run python solucion/paso06b_refuerzo_hibrido.py --solo-estatico

    # Corrida completa en Colab Pro GPU (~30 min los 3 modelos):
    PYTHONHASHSEED=0 uv run python solucion/paso06b_refuerzo_hibrido.py
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import onnx
import torch

TP_DIR = Path(__file__).resolve().parents[1]
SOLUCION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TP_DIR))
sys.path.insert(0, str(SOLUCION_DIR))

import datos  # noqa: E402
import evaluar  # noqa: E402
import modelos  # noqa: E402
from paso01_diagnostico import (  # noqa: E402
    SALIDAS_DIR,
    desglosar_por_etapa,
    imprimir_desglose,
    imprimir_resumen_val,
    medir_estatico,
    registrar_historial,
    validar_int8_en_val,
)
from paso02_pruning import entrenar_modelo, evaluar_torch  # noqa: E402

CANDIDATOS_HIBRIDOS: dict[str, dict] = {
    "paso06b_hibrida_basic_comp": {
        "descripcion": "DWS (16x16) + 2x Basic denso (8x8, 38 ch) -> menor score para Plata/Competencia",
        "meta_fisica": "Plata",
        "cfg": {
            "stem": (16, 1),
            "stages": [
                ("dws", 32, 1, 2, 1),
                ("dws", 36, 1, 1, 1),
                ("dws", 38, 1, 2, 1),
                ("basic", 38, 2, 1, 1),
            ],
            "head": 96,
        },
    },
    "paso06b_hibrida_basic_plata": {
        "descripcion": "DWS (16x16) + 3x Basic denso (8x8, 38 ch) -> reemplazo directo de InvRes en Plata",
        "meta_fisica": "Plata",
        "cfg": {
            "stem": (16, 1),
            "stages": [
                ("dws", 36, 1, 2, 1),
                ("dws", 36, 1, 1, 1),
                ("dws", 38, 1, 2, 1),
                ("basic", 38, 3, 1, 1),
            ],
            "head": 96,
        },
    },
    "paso06b_hibrida_basic_bronce": {
        "descripcion": "DWS + 1x Basic (16x16, 28 ch) + 3x Basic (8x8, 42 ch) -> seguro dedicado de Bronce",
        "meta_fisica": "Bronce",
        "cfg": {
            "stem": (16, 1),
            "stages": [
                ("dws", 28, 1, 2, 1),
                ("basic", 28, 1, 1, 1),
                ("dws", 42, 1, 2, 1),
                ("basic", 42, 3, 1, 1),
            ],
            "head": 96,
        },
    },
}


def perfilar_hibrido(nombre: str, cfg: dict, calib_rapida: list[torch.Tensor]) -> dict:
    modelo = modelos.construir(cfg)
    modelo.train()
    with torch.no_grad():
        modelo(torch.randn(8, 3, 32, 32))
    modelo.eval()

    est = medir_estatico(modelo)
    if est["errores"]:
        raise ValueError(f"Errores en {nombre}: {est['errores']}")

    with tempfile.TemporaryDirectory() as tmp:
        ruta_onnx = Path(tmp) / f"{nombre}.onnx"
        ruta_espdl = Path(tmp) / f"{nombre}.espdl"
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
    info = {
        "nombre": nombre,
        "capas_con_peso": capas,
        "parametros": est["parametros"],
        "pesos_bytes": pesos_bytes,
        "pico_activaciones_bytes": est["pico_activaciones_bytes"],
        "pico_en": est["pico_en"],
        "macs": est["macs"],
        "niveles_fisicos": niveles_fisicos,
    }
    info["score_est"] = round(evaluar.score(info), 6)
    return info


def imprimir_tabla_paso06b(registros: list[tuple[str, dict]]) -> None:
    print("\n" + "=" * 124)
    print("RESUMEN CONSOLIDADO DEL PASO 6b (formato tabla BITACORA.md — todos evaluados en val[512:])")
    print(
        f"{'Etiqueta':<30} | {'Capas':>5} | {'Paráms':>8} | {'Pesos .espdl':>18} | "
        f"{'RAM':>7} | {'MACs':>7} | {'Float':>6} | {'INT8':>6} | {'Caída':>7} | {'Niveles (val)':<14} | {'Score':>6}"
    )
    print("-" * 124)
    for etiq, r in registros:
        nivs = ", ".join(r["niveles_en_val"]) if r["niveles_en_val"] else "ninguno"
        espdl_str = f"{evaluar.kb(r['pesos_bytes'])} ({r['pesos_bytes']:,}B)"
        print(
            f"{etiq:<30} | {r['capas_con_peso']:>5d} | {r['parametros']:>8,d} | {espdl_str:>18} | "
            f"{evaluar.kb(r['pico_activaciones_bytes']):>7} | {r['macs'] / 1e6:>5.2f}M | "
            f"{100 * r['acc_float']:>5.2f}% | {100 * r['acc_int8']:>5.2f}% | "
            f"{r['caida_int8_pts']:>+6.2f} | {nivs:<14} | {r['score']:>6.4f}"
        )
    print("=" * 124)


def main() -> int:
    evaluar.fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo-estatico", action="store_true", help="Verifica cotas físicas sin entrenar.")
    ap.add_argument(
        "--candidatos",
        nargs="+",
        default=list(CANDIDATOS_HIBRIDOS.keys()),
        choices=list(CANDIDATOS_HIBRIDOS.keys()),
    )
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--alpha-kd", type=float, default=0.5)
    ap.add_argument("--T-kd", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device-val", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    calib_rapida = [torch.randn(32, 3, 32, 32), torch.randn(32, 3, 32, 32)]
    perfiles = [perfilar_hibrido(et, CANDIDATOS_HIBRIDOS[et]["cfg"], calib_rapida) for et in args.candidatos]

    print("\n=== Chequeo físico de candidatos híbridos DWS + Basic ===")
    print(
        f"{'Etiqueta':<30} | {'Capas':>5} | {'Paráms':>7} | "
        f"{'.espdl':>18} | {'RAM':>8} | {'MACs':>7} | {'Score':>7} | {'Niveles físicos'}"
    )
    print("-" * 112)
    for p in perfiles:
        meta = CANDIDATOS_HIBRIDOS[p["nombre"]]["meta_fisica"]
        if meta not in p["niveles_fisicos"]:
            raise RuntimeError(f"{p['nombre']} no cumple las cotas físicas de {meta}: {p['niveles_fisicos']}")
        espdl_s = f"{evaluar.kb(p['pesos_bytes'])} ({p['pesos_bytes']:,}B)"
        print(
            f"{p['nombre']:<30} | {p['capas_con_peso']:>5d} | {p['parametros']:>7,d} | "
            f"{espdl_s:>18} | {evaluar.kb(p['pico_activaciones_bytes']):>8} | "
            f"{p['macs'] / 1e6:>5.2f} M | {p['score_est']:>7.4f} | {', '.join(p['niveles_fisicos'])}"
        )

    etiq_ref = (
        "paso06b_hibrida_basic_plata"
        if "paso06b_hibrida_basic_plata" in args.candidatos
        else args.candidatos[0]
    )
    imprimir_desglose(etiq_ref, desglosar_por_etapa(modelos.construir(CANDIDATOS_HIBRIDOS[etiq_ref]["cfg"])))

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

    SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
    todos_los_modelos: list[tuple[str, dict]] = []
    logs_experimentos: list[dict] = []

    for idx, etiq in enumerate(args.candidatos, start=1):
        info_cand = CANDIDATOS_HIBRIDOS[etiq]
        cfg = info_cand["cfg"]
        print(
            f"\n--- [{idx}/{len(args.candidatos)}] {etiq}: {info_cand['descripcion']}\n"
            f"    ({args.epocas} épocas, lr={args.lr}, KD suave alpha={args.alpha_kd}, T={args.T_kd}) ---"
        )
        torch.manual_seed(args.seed)
        mod = modelos.construir(cfg)
        mejor_sd, mejor_val, hist = entrenar_modelo(
            modelo=mod,
            xtr=xtr,
            ytr=ytr,
            xva=xva_eval,
            yva=yva_eval,
            epocas=args.epocas,
            lr=args.lr,
            wd=args.wd,
            bs=args.bs,
            teacher=teacher_r56,
            alpha=args.alpha_kd,
            T=args.T_kd,
            prefijo=etiq,
        )

        mod_limpio = modelos.construir(cfg)
        mod_limpio.load_state_dict(mejor_sd)
        ruta_pth = SALIDAS_DIR / f"{etiq}.pth"
        ruta_onnx = SALIDAS_DIR / f"{etiq}.onnx"
        torch.save(
            {"etiqueta": etiq, "topologia": etiq, "cfg": cfg, "state_dict": mod_limpio.state_dict()},
            ruta_pth,
        )
        modelos.exportar_onnx(mod_limpio, ruta_onnx)

        res_val = validar_int8_en_val(ruta_onnx, device=args.device_val)
        res_val["topologia"] = etiq
        res_val["mejor_val_float_train"] = round(mejor_val, 6)
        imprimir_resumen_val(res_val)
        registrar_historial(etiqueta=etiq, paso="paso06b_refuerzo_hibrido", resultado=res_val)

        todos_los_modelos.append((etiq, res_val))
        logs_experimentos.append({"etiqueta": etiq, "cfg": cfg, "historia": hist, "validacion": res_val})

    imprimir_tabla_paso06b(todos_los_modelos)

    for niv in ("Bronce", "Plata"):
        cands = [(et, r) for et, r in todos_los_modelos if niv in r["niveles_en_val"]]
        if cands:
            et_m, r_m = max(cands, key=lambda x: x[1]["acc_int8"])
            print(
                f"★ Mejor {niv:<6} del Paso 6b (por Acc INT8): {et_m} -> "
                f"INT8={100 * r_m['acc_int8']:.2f}% | Float={100 * r_m['acc_float']:.2f}% | "
                f"Caída={r_m['caida_int8_pts']:+.2f} pts | .espdl={evaluar.kb(r_m['pesos_bytes'])} | "
                f"RAM={evaluar.kb(r_m['pico_activaciones_bytes'])} | MACs={r_m['macs'] / 1e6:.2f}M | "
                f"Score={r_m['score']:.4f}"
            )

    compiten = [(et, r) for et, r in todos_los_modelos if r["compite_en_val"]]
    if compiten:
        et_c, r_c = min(compiten, key=lambda x: (x[1]["score"], -x[1]["acc_int8"]))
        print(
            f"★ Mejor COMPETENCIA del Paso 6b (menor score con Bronce cumplido): {et_c} -> "
            f"Score={r_c['score']:.4f} | INT8={100 * r_c['acc_int8']:.2f}% | "
            f"Niveles={', '.join(r_c['niveles_en_val'])}"
        )

    ruta_log = SALIDAS_DIR / "paso06b_refuerzo_hibrido.log.json"
    ruta_log.write_text(
        json.dumps(
            {
                "args": {k: str(v) for k, v in vars(args).items()},
                "perfiles_fisicos": perfiles,
                "experimentos": logs_experimentos,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Log integral del Paso 6b guardado en: {ruta_log.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())