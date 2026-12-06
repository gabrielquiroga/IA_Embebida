"""
Paso 6c — Consolidación de Bronce con Familia ResNet 100% Basic + KD Suave Sostenida.

Resuelve el margen de Bronce (<= 160 KB .espdl, <= 32 KB RAM, <= 30 M MACs, >= 63% INT8)
usando exclusivamente bloques "basic" densos (groups=1, caída PTQ < 0.8 pts en esp-ppq),
weight_decay=5e-4 (regularización nativa de ResNet) y KD suave (T=2.0, alpha=0.5):

  Camino 1 — Poda estructurada iterativa suave en 4 escalones desde baseline_resnet56.pth:
    1. paso06c_poda_r56_e1          : (16,32,64)x9 -> (14,30,56)x7 (30 ep FT KD suave)
    2. paso06c_poda_r56_e2          : (14,30,56)x7 -> (12,26,48)x5 (35 ep FT KD suave)
    3. paso06c_poda_r56_e3          : (12,26,48)x5 -> (11,24,44)x4 (40 ep FT KD suave)
    4. paso06c_poda_resnet_bronce   : (11,24,44)x4 -> (10,22,40)x3 (120 ep FT KD suave -> Bronce)

  Camino 2 — Entrenamiento completo desde cero (200 épocas, lr=0.1, wd=5e-4, KD suave):
    5. paso06c_scratch_resnet_cifar : (10,22,40)x3 clásica (comparación directa vs Camino 1)
    6. paso06c_scratch_resnet_s2    : stem=12 + Basic(26)x3 (16x16) + Basic(40)x3 (8x8)
                                      (16 capas, más parámetros densos, 25 KB RAM y score=0.1337)

Uso:
    # Verificación física rápida en WSL o Colab (< 12 s):
    PYTHONHASHSEED=0 uv run python solucion/paso06c_resnet_bronce.py --solo-estatico

    # Corrida completa en Colab Pro GPU (~35 min los 6 modelos):
    PYTHONHASHSEED=0 uv run python solucion/paso06c_resnet_bronce.py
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
from paso02_pruning import (  # noqa: E402
    entrenar_modelo,
    evaluar_torch,
    podar_resnet_estructurado,
)

_, BRONCE_PESOS_MAX, BRONCE_RAM_MAX, BRONCE_MACS_MAX, _ = next(
    niv for niv in evaluar.NIVELES if niv[0].lower() == "bronce"
)

# (etiqueta, anchos_destino, bloques_por_etapa, epocas_ft, lr_ft)
ESCALONES_PODA_SUAVE: list[tuple[str, tuple[int, int, int], int, int, float]] = [
    ("paso06c_poda_r56_e1", (14, 30, 56), 7, 30, 0.015),
    ("paso06c_poda_r56_e2", (12, 26, 48), 5, 35, 0.020),
    ("paso06c_poda_r56_e3", (11, 24, 44), 4, 40, 0.020),
    ("paso06c_poda_resnet_bronce", (10, 22, 40), 3, 120, 0.025),
]

CFG_RESNET_CIFAR_BRONCE = modelos.resnet_cifar(3, anchos=(10, 22, 40))
CFG_RESNET_S2_BRONCE = {
    "stem": (12, 1),
    "stages": [
        ("basic", 26, 3, 2, 1),
        ("basic", 40, 3, 2, 1),
    ],
}


def perfilar_resnet(nombre: str, cfg: dict, calib_rapida: list[torch.Tensor]) -> dict:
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


def guardar_validar_y_registrar(
    etiqueta: str,
    topologia: str,
    cfg: dict,
    mejor_sd: dict[str, torch.Tensor],
    mejor_val_float: float,
    device_val: str,
    extra: dict | None = None,
) -> tuple[modelos.Red, dict]:
    SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
    modelo_limpio = modelos.construir(cfg)
    modelo_limpio.load_state_dict(mejor_sd)

    ruta_pth = SALIDAS_DIR / f"{etiqueta}.pth"
    ruta_onnx = SALIDAS_DIR / f"{etiqueta}.onnx"

    torch.save(
        {"etiqueta": etiqueta, "topologia": topologia, "cfg": cfg, "state_dict": modelo_limpio.state_dict()},
        ruta_pth,
    )
    modelos.exportar_onnx(modelo_limpio, ruta_onnx)

    res_val = validar_int8_en_val(ruta_onnx, device=device_val)
    res_val["topologia"] = topologia
    res_val["mejor_val_float_train"] = round(mejor_val_float, 6)
    if extra:
        res_val.update(extra)

    imprimir_resumen_val(res_val)
    registrar_historial(etiqueta=etiqueta, paso="paso06c_resnet_bronce", resultado=res_val)
    return modelo_limpio, res_val


def imprimir_tabla_paso06c(registros: list[tuple[str, dict]]) -> None:
    print("\n" + "=" * 124)
    print("RESUMEN CONSOLIDADO DEL PASO 6c (formato tabla BITACORA.md — todos evaluados en val[512:])")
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
    ap.add_argument("--calib-imgs", type=int, default=640)
    ap.add_argument("--epocas-scratch", type=int, default=200)
    ap.add_argument("--lr-scratch", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4, help="Weight decay nativo de ResNet en entrenar.py.")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--alpha-kd", type=float, default=0.5)
    ap.add_argument("--T-kd", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device-val", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    calib_rapida = [torch.randn(32, 3, 32, 32), torch.randn(32, 3, 32, 32)]
    perfiles = [
        perfilar_resnet(et, modelos.resnet_cifar(blq, anchos), calib_rapida)
        for et, anchos, blq, _, _ in ESCALONES_PODA_SUAVE
    ] + [
        perfilar_resnet("paso06c_scratch_resnet_cifar", CFG_RESNET_CIFAR_BRONCE, calib_rapida),
        perfilar_resnet("paso06c_scratch_resnet_s2", CFG_RESNET_S2_BRONCE, calib_rapida),
    ]

    print(
        f"\n=== Chequeo físico de candidatos ResNet 100% Basic "
        f"(meta Bronce <= {evaluar.kb(BRONCE_PESOS_MAX)} .espdl | <= {evaluar.kb(BRONCE_RAM_MAX)} RAM | "
        f"<= {BRONCE_MACS_MAX / 1e6:.1f} M MACs) ==="
    )
    print(
        f"{'Etiqueta':<30} | {'Capas':>5} | {'Paráms':>7} | "
        f"{'.espdl':>18} | {'RAM':>8} | {'MACs':>7} | {'Score':>7} | {'Niveles físicos'}"
    )
    print("-" * 112)
    for p in perfiles:
        espdl_s = f"{evaluar.kb(p['pesos_bytes'])} ({p['pesos_bytes']:,}B)"
        nivs_f = ", ".join(p["niveles_fisicos"]) or "ninguno (escalón previo)"
        print(
            f"{p['nombre']:<30} | {p['capas_con_peso']:>5d} | {p['parametros']:>7,d} | "
            f"{espdl_s:>18} | {evaluar.kb(p['pico_activaciones_bytes']):>8} | "
            f"{p['macs'] / 1e6:>5.2f} M | {p['score_est']:>7.4f} | {nivs_f}"
        )

    for p_meta in perfiles[-3:]:
        if "Bronce" not in p_meta["niveles_fisicos"]:
            raise RuntimeError(f"{p_meta['nombre']} no cumple Bronce físico: {p_meta}")

    imprimir_desglose("paso06c_scratch_resnet_s2", desglosar_por_etapa(modelos.construir(CFG_RESNET_S2_BRONCE)))

    if args.solo_estatico:
        return 0

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDispositivo de entrenamiento: {dev}")

    d = datos.cargar_splits()
    xtr = datos.normalizar(d["train"][0].to(dev))
    ytr = d["train"][1].to(dev)
    xva_eval = datos.normalizar(d["val"][0][evaluar.N_CALIB:].to(dev))
    yva_eval = d["val"][1][evaluar.N_CALIB:].to(dev)
    x_calib = xtr[:args.calib_imgs]

    ck_base = torch.load(TP_DIR / "baseline_resnet56.pth", map_location=dev)
    teacher = modelos.construir(ck_base["cfg"]).to(dev)
    teacher.load_state_dict(ck_base["state_dict"])
    teacher.eval()
    acc_teacher = evaluar_torch(teacher, xva_eval, yva_eval)
    print(f"Profesor KD (baseline_resnet56.pth): val[512:] float = {100 * acc_teacher:.2f}%")

    todos_los_modelos: list[tuple[str, dict]] = []
    logs_experimentos: list[dict] = []

    # -----------------------------------------------------------------------
    # CAMINO 1: Poda estructurada iterativa suave en 4 escalones + KD suave
    # -----------------------------------------------------------------------
    print("\n=== Camino 1: Poda estructurada iterativa suave en 4 escalones desde ResNet-56 ===")
    mod_actual = modelos.construir(ck_base["cfg"])
    mod_actual.load_state_dict(ck_base["state_dict"])
    cfg_actual = ck_base["cfg"]

    for idx, (etiq, anchos_dst, blq_dst, ep_ft, lr_ft) in enumerate(ESCALONES_PODA_SUAVE, start=1):
        podado, cfg_podado, detalle = podar_resnet_estructurado(
            modelo_origen=mod_actual.to(dev),
            cfg_origen=cfg_actual,
            anchos_destino=anchos_dst,
            bloques_destino=blq_dst,
            x_calib=x_calib,
        )
        acc_post_poda = evaluar_torch(podado.to(dev), xva_eval, yva_eval)
        print(
            f"\n--- [Camino 1 - {idx}/4] {etiq}: -> {anchos_dst}x{blq_dst} | "
            f"recién podado={100 * acc_post_poda:.2f}% | {ep_ft} ep, lr={lr_ft}, wd={args.wd} ---"
        )
        torch.manual_seed(args.seed)
        sd_ft, val_ft, hist_ft = entrenar_modelo(
            modelo=podado,
            xtr=xtr,
            ytr=ytr,
            xva=xva_eval,
            yva=yva_eval,
            epocas=ep_ft,
            lr=lr_ft,
            wd=args.wd,
            bs=args.bs,
            teacher=teacher,
            alpha=args.alpha_kd,
            T=args.T_kd,
            prefijo=etiq,
        )
        mod_actual, res_val = guardar_validar_y_registrar(
            etiqueta=etiq,
            topologia=f"resnet_cifar_{anchos_dst}x{blq_dst}",
            cfg=cfg_podado,
            mejor_sd=sd_ft,
            mejor_val_float=val_ft,
            device_val=args.device_val,
            extra={
                "camino": "C1_poda_suave_resnet",
                "acc_post_poda_sin_ft": round(acc_post_poda, 6),
                "kd_alpha": args.alpha_kd,
                "kd_T": args.T_kd,
            },
        )
        cfg_actual = cfg_podado
        todos_los_modelos.append((etiq, res_val))
        logs_experimentos.append(
            {"etiqueta": etiq, "detalle_poda": detalle, "historia": hist_ft, "validacion": res_val}
        )

    # -----------------------------------------------------------------------
    # CAMINO 2: Entrenamiento desde cero (200 épocas, wd=5e-4, KD suave)
    # -----------------------------------------------------------------------
    print(
        f"\n=== Camino 2: Entrenamiento desde cero ({args.epocas_scratch} épocas, "
        f"lr={args.lr_scratch}, wd={args.wd}, KD suave T={args.T_kd}, alpha={args.alpha_kd}) ==="
    )
    for etiq_sc, topo_sc, cfg_sc, desc_sc in [
        (
            "paso06c_scratch_resnet_cifar",
            "resnet_cifar_(10,22,40)x3",
            CFG_RESNET_CIFAR_BRONCE,
            "ResNet (10,22,40)x3 clásica desde cero + KD suave",
        ),
        (
            "paso06c_scratch_resnet_s2",
            "resnet_s2_(12,26,40)",
            CFG_RESNET_S2_BRONCE,
            "ResNet S2 stem=12 + Basic(26)x3 + Basic(40)x3 desde cero + KD suave",
        ),
    ]:
        print(f"\n--- [{etiq_sc}] {desc_sc} ---")
        torch.manual_seed(args.seed)
        mod_sc = modelos.construir(cfg_sc)
        sd_sc, val_sc, hist_sc = entrenar_modelo(
            modelo=mod_sc,
            xtr=xtr,
            ytr=ytr,
            xva=xva_eval,
            yva=yva_eval,
            epocas=args.epocas_scratch,
            lr=args.lr_scratch,
            wd=args.wd,
            bs=args.bs,
            teacher=teacher,
            alpha=args.alpha_kd,
            T=args.T_kd,
            prefijo=etiq_sc,
        )
        _, res_sc = guardar_validar_y_registrar(
            etiqueta=etiq_sc,
            topologia=topo_sc,
            cfg=cfg_sc,
            mejor_sd=sd_sc,
            mejor_val_float=val_sc,
            device_val=args.device_val,
            extra={
                "camino": "C2_scratch_resnet",
                "kd_alpha": args.alpha_kd,
                "kd_T": args.T_kd,
            },
        )
        todos_los_modelos.append((etiq_sc, res_sc))
        logs_experimentos.append({"etiqueta": etiq_sc, "cfg": cfg_sc, "historia": hist_sc, "validacion": res_sc})

    imprimir_tabla_paso06c(todos_los_modelos)

    cumplen_bronce = [(et, r) for et, r in todos_los_modelos if "Bronce" in r["niveles_en_val"]]
    if cumplen_bronce:
        et_b, r_b = max(cumplen_bronce, key=lambda x: x[1]["acc_int8"])
        print(
            f"\n★ GANADOR BRONCE EN val[512:]: {et_b} -> "
            f"INT8={100 * r_b['acc_int8']:.2f}% | Float={100 * r_b['acc_float']:.2f}% | "
            f"Caída={r_b['caida_int8_pts']:+.2f} pts | .espdl={evaluar.kb(r_b['pesos_bytes'])} | "
            f"RAM={evaluar.kb(r_b['pico_activaciones_bytes'])} | MACs={r_b['macs'] / 1e6:.2f}M | "
            f"Score={r_b['score']:.4f}"
        )

    ruta_log = SALIDAS_DIR / "paso06c_resnet_bronce.log.json"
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
    print(f"Log integral del Paso 6c guardado en: {ruta_log.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())