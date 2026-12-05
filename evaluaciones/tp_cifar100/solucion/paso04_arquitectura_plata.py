"""
Paso 4 — Arquitectura Separable Agrandada + Poda Estructurada Iterativa y Ablación de KD.

Ejecuta en ~22 min (Colab T4 GPU + validación esp-ppq en CPU) y registra CADA modelo entrenado:
  1. Micro-NAS inicial (4 topologías separables x 35 épocas CE a escala 1.00x) -> elige por Acc INT8.
  2. Semilla separable agrandada (escala 1.35x, 200 épocas CE) -> tronco de poda y Teacher Assistant.
  3. Escalera de poda estructurada iterativa (~15% canales/paso + 40 épocas FT CE):
       1.35x -> 1.15x (Bronce) -> 1.00x (Plata) -> 0.85x (Competencia A) -> 0.72x (Competencia B).
  4. Comparación controlada de KD suave (T=2.0, alpha=0.5) sobre el mismo corte 1.15x -> 1.00x:
       CE puro vs. KD con Teacher Assistant (semilla 1.35x) vs. KD con baseline_resnet56.pth.

Uso:
    # Verificación física rápida en WSL sin entrenar (~10 s):
    PYTHONHASHSEED=0 uv run python solucion/paso04_arquitectura_plata.py --solo-estatico

    # Corrida completa en Colab Pro GPU (~22 min):
    PYTHONHASHSEED=0 uv run python solucion/paso04_arquitectura_plata.py
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn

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
)

_, PLATA_PESOS_MAX, PLATA_RAM_MAX, PLATA_MACS_MAX, _ = next(
    niv for niv in evaluar.NIVELES if niv[0].lower() == "plata"
)


# ---------------------------------------------------------------------------
# 1. Espacio de topologías separables (definidas a escala Plata = 1.00x)
#    Cada bloque va con n=1 para permitir poda estructurada capa por capa.
# ---------------------------------------------------------------------------

ESPACIO_TOPOLOGIAS: dict[str, dict] = {
    "dws_8x8_profunda": {
        "descripcion": "DWS pura profunda manteniendo 8x8 (15 capas, head=128)",
        "cfg": {
            "stem": (16, 1),
            "stages": [
                ("dws", 40, 1, 2, 1),
                ("dws", 40, 1, 1, 1),
                ("dws", 80, 1, 2, 1),
                ("dws", 80, 1, 1, 1),
                ("dws", 96, 1, 1, 1),
                ("dws", 112, 1, 1, 1),
            ],
            "head": 128,
        },
    },
    "dws_4x4_ancha": {
        "descripcion": "DWS pura bajando a 4x4 con etapas más anchas (15 capas, head=160)",
        "cfg": {
            "stem": (16, 1),
            "stages": [
                ("dws", 40, 1, 2, 1),
                ("dws", 48, 1, 1, 1),
                ("dws", 88, 1, 2, 1),
                ("dws", 96, 1, 1, 1),
                ("dws", 128, 1, 2, 1),
                ("dws", 144, 1, 1, 1),
            ],
            "head": 160,
        },
    },
    "dws_8x8_compacta": {
        "descripcion": "DWS pura compacta en 8x8 (13 capas, menor overhead .espdl, head=128)",
        "cfg": {
            "stem": (16, 1),
            "stages": [
                ("dws", 44, 1, 2, 1),
                ("dws", 44, 1, 1, 1),
                ("dws", 88, 1, 2, 1),
                ("dws", 88, 1, 1, 1),
                ("dws", 112, 1, 1, 1),
            ],
            "head": 128,
        },
    },
    "hibrida_dws_ir_8x8": {
        "descripcion": "Híbrida DWS (16x16) + 3x InvRes(exp=2) con atajo en 8x8 (18 capas, head=128)",
        "cfg": {
            "stem": (16, 1),
            "stages": [
                ("dws", 36, 1, 2, 1),
                ("dws", 36, 1, 1, 1),
                ("dws", 64, 1, 2, 1),
                ("ir", 64, 1, 1, 2),
                ("ir", 64, 1, 1, 2),
                ("ir", 64, 1, 1, 2),
            ],
            "head": 128,
        },
    },
}

# Escalones de la cadena: (sufijo_etiqueta, factor_ancho, tope_canales_stem)
ESCALONES_PODA: list[tuple[str, float, int]] = [
    ("iter1_bronce", 1.15, 18),
    ("iter2_plata", 1.00, 16),
    ("iter3_comp_a", 0.85, 14),
    ("iter4_comp_b", 0.72, 12),
]
FACTOR_SEMILLA = (1.35, 22)


# ---------------------------------------------------------------------------
# 2. Escalado de canales y poda estructurada para redes "dws" / "ir"
# ---------------------------------------------------------------------------

def _redondear_par(x: float, minimo: int = 8) -> int:
    return max(minimo, int(round(x / 2.0)) * 2)


def escalar_cfg_separable(cfg_base: dict, factor: float, max_stem: int | None = None) -> dict:
    """Escala todos los anchos de `cfg_base` por `factor` respetando múltiplos de 2 y topes de RAM."""
    c_stem = _redondear_par(cfg_base["stem"][0] * factor, minimo=8)
    if max_stem is not None:
        c_stem = min(c_stem, max_stem)

    stages = []
    for tipo, cout, n, stride, exp in cfg_base["stages"]:
        if n != 1:
            raise ValueError("Cada entrada de cfg_base['stages'] debe tener n=1 para poda por capa.")
        c_new = _redondear_par(cout * factor, minimo=12)
        if factor <= 1.0 and tipo == "ir" and exp == 2:
            c_new = min(c_new, 72)
        stages.append((tipo, c_new, 1, stride, exp))

    head = _redondear_par(cfg_base["head"] * factor, minimo=48) if cfg_base.get("head") else None
    return {"stem": (c_stem, cfg_base["stem"][1]), "stages": stages, "head": head}


def _copiar_conv_bn_separable(
    dst_seq: nn.Sequential,
    src_seq: nn.Sequential,
    idx_in: torch.Tensor,
    idx_out: torch.Tensor,
) -> None:
    """Copia pesos Conv2d (estándar o depthwise groups=C) + parámetros/estadísticas BatchNorm2d."""
    dst_conv, dst_bn = dst_seq[0], dst_seq[1]
    src_conv, src_bn = src_seq[0], src_seq[1]

    if dst_conv.groups > 1:
        # Depthwise conv: tensor de pesos [C, 1, k, k] asociado 1 a 1 con cada canal
        dst_conv.weight.copy_(src_conv.weight[idx_out])
    else:
        dst_conv.weight.copy_(src_conv.weight[idx_out][:, idx_in])

    dst_bn.weight.copy_(src_bn.weight[idx_out])
    dst_bn.bias.copy_(src_bn.bias[idx_out])
    dst_bn.running_mean.copy_(src_bn.running_mean[idx_out])
    dst_bn.running_var.copy_(src_bn.running_var[idx_out])
    dst_bn.num_batches_tracked.copy_(src_bn.num_batches_tracked)


def podar_red_separable(
    modelo_origen: modelos.Red,
    cfg_origen: dict,
    cfg_destino: dict,
    x_calib: torch.Tensor,
    bs: int = 128,
) -> tuple[modelos.Red, dict]:
    """
    Poda estructurada por activación media E[|A|] (ejemplos/pruning/script03.py)
    compatible tanto con bloques DWS como con bloques InvRes con atajo residual.
    """
    n_stages = len(cfg_origen["stages"])
    tiene_head = bool(cfg_origen.get("head"))

    modelo_origen.eval()
    acum_out: dict[int, list[torch.Tensor]] = {}
    acum_mid: dict[int, list[torch.Tensor]] = {}
    hooks = []

    for idx, mod in enumerate(modelo_origen.features):
        hooks.append(
            mod.register_forward_hook(
                lambda m, inp, out, k=idx: acum_out.setdefault(k, []).append(
                    out.detach().float().abs().mean(dim=(0, 2, 3)).cpu()
                )
            )
        )
        if 1 <= idx <= n_stages and isinstance(mod, modelos.InvRes) and len(mod.f) == 3:
            hooks.append(
                mod.f[1].register_forward_hook(
                    lambda m, inp, out, k=idx: acum_mid.setdefault(k, []).append(
                        out.detach().float().abs().mean(dim=(0, 2, 3)).cpu()
                    )
                )
            )

    dev = next(modelo_origen.parameters()).device
    with torch.no_grad():
        for i in range(0, len(x_calib), bs):
            modelo_origen(x_calib[i:i + bs].to(dev))

    for h in hooks:
        h.remove()

    imp_out = {k: torch.stack(v).mean(0) for k, v in acum_out.items()}
    imp_mid = {k: torch.stack(v).mean(0) for k, v in acum_mid.items()}

    # Bloques InvRes con atajo activo (res=True) comparten el mismo carril de canales
    src_cpu = modelo_origen.eval().cpu()
    grupos: list[list[int]] = [[0]]
    for s_i in range(n_stages):
        f_idx = s_i + 1
        blk = src_cpu.features[f_idx]
        if isinstance(blk, modelos.InvRes) and blk.res:
            grupos[-1].append(f_idx)
        else:
            grupos.append([f_idx])
    if tiene_head:
        grupos.append([n_stages + 1])

    anchos_dst: dict[int, int] = {0: cfg_destino["stem"][0]}
    for s_i, (_, cout_d, _, _, _) in enumerate(cfg_destino["stages"]):
        anchos_dst[s_i + 1] = cout_d
    if tiene_head:
        anchos_dst[n_stages + 1] = int(cfg_destino["head"])

    keeps: dict[int, torch.Tensor] = {}
    for g in grupos:
        imp_g = torch.stack([imp_out[k] for k in g]).mean(0)
        c_dest = anchos_dst[g[0]]
        if c_dest > len(imp_g):
            raise ValueError(f"c_dest={c_dest} supera canales origen={len(imp_g)} en grupo {g}")
        keep = imp_g.topk(c_dest).indices.sort().values
        for k in g:
            keeps[k] = keep

    podado = modelos.construir(cfg_destino).eval()
    with torch.no_grad():
        _copiar_conv_bn_separable(podado.features[0], src_cpu.features[0], torch.arange(3), keeps[0])
        for s_i in range(n_stages):
            f_idx = s_i + 1
            keep_in = keeps[f_idx - 1]
            keep_out = keeps[f_idx]
            s_blk = src_cpu.features[f_idx]
            d_blk = podado.features[f_idx]

            if isinstance(s_blk, modelos.DWS):
                _copiar_conv_bn_separable(d_blk.f[0], s_blk.f[0], keep_in, keep_in)
                _copiar_conv_bn_separable(d_blk.f[1], s_blk.f[1], keep_in, keep_out)
            elif isinstance(s_blk, modelos.InvRes):
                if len(s_blk.f) == 3:
                    mid_dest = d_blk.f[0][0].out_channels
                    keep_m = imp_mid[f_idx].topk(mid_dest).indices.sort().values
                    _copiar_conv_bn_separable(d_blk.f[0], s_blk.f[0], keep_in, keep_m)
                    _copiar_conv_bn_separable(d_blk.f[1], s_blk.f[1], keep_m, keep_m)
                    _copiar_conv_bn_separable(d_blk.f[2], s_blk.f[2], keep_m, keep_out)
                else:
                    _copiar_conv_bn_separable(d_blk.f[0], s_blk.f[0], keep_in, keep_in)
                    _copiar_conv_bn_separable(d_blk.f[1], s_blk.f[1], keep_in, keep_out)

        if tiene_head:
            h_idx = n_stages + 1
            _copiar_conv_bn_separable(
                podado.features[h_idx], src_cpu.features[h_idx], keeps[h_idx - 1], keeps[h_idx]
            )
            keep_fc = keeps[h_idx]
        else:
            keep_fc = keeps[n_stages]

        podado.fc.weight.copy_(src_cpu.fc.weight[:, keep_fc])
        podado.fc.bias.copy_(src_cpu.fc.bias)

    resumen_canales = {
        "stem": int(keeps[0].numel()),
        "stages": [int(keeps[i + 1].numel()) for i in range(n_stages)],
        "head": int(keeps[n_stages + 1].numel()) if tiene_head else None,
    }
    return podado, resumen_canales


# ---------------------------------------------------------------------------
# 3. Perfilado físico, frente de Pareto y guardado/validación obligatoria (Regla 6)
# ---------------------------------------------------------------------------

def pareto_front(accs: list[float], scores: list[float]) -> list[int]:
    """Índices de los puntos Pareto-óptimos (maximizar accuracy, minimizar score)."""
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


def perfilar_topologia_base(nombre: str, cfg: dict, calib_rapida: list[torch.Tensor]) -> dict:
    """Mide parámetros, capas, RAM, MACs y bytes .espdl de una configuración base (1.00x)."""
    modelo = modelos.construir(cfg)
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

    info = {
        "nombre": nombre,
        "capas_con_peso": capas,
        "parametros": est["parametros"],
        "pesos_bytes": pesos_bytes,
        "pico_activaciones_bytes": est["pico_activaciones_bytes"],
        "macs": est["macs"],
    }
    info["score_est"] = round(evaluar.score(info), 6)
    info["cumple_fisico_plata"] = (
        pesos_bytes <= PLATA_PESOS_MAX
        and est["pico_activaciones_bytes"] <= PLATA_RAM_MAX
        and est["macs"] <= PLATA_MACS_MAX
    )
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
    """
    Cumple estrictamente la Regla 6: exporta .pth y .onnx, valida float e INT8 en val[512:]
    con esp-ppq y registra todas las métricas en historial.json.
    """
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
    registrar_historial(etiqueta=etiqueta, paso="paso04_arquitectura_plata", resultado=res_val)
    return modelo_limpio, res_val


def imprimir_tabla_bitacora(registros: list[tuple[str, dict]]) -> None:
    """Imprime todos los modelos entrenados en el Paso 4 con las columnas exactas de BITACORA.md."""
    print("\n" + "=" * 122)
    print("RESUMEN CONSOLIDADO DEL PASO 4 (formato tabla BITACORA.md — todos evaluados en val[512:])")
    print(
        f"{'Etiqueta':<28} | {'Capas':>5} | {'Paráms':>8} | {'Pesos .espdl':>18} | "
        f"{'RAM':>7} | {'MACs':>7} | {'Float':>6} | {'INT8':>6} | {'Caída':>7} | {'Niveles (val)':<14} | {'Score':>6}"
    )
    print("-" * 122)
    for etiq, r in registros:
        nivs = ", ".join(r["niveles_en_val"]) if r["niveles_en_val"] else "ninguno"
        espdl_str = f"{evaluar.kb(r['pesos_bytes'])} ({r['pesos_bytes']:,}B)"
        print(
            f"{etiq:<28} | {r['capas_con_peso']:>5d} | {r['parametros']:>8,d} | {espdl_str:>18} | "
            f"{evaluar.kb(r['pico_activaciones_bytes']):>7} | {r['macs'] / 1e6:>5.2f}M | "
            f"{100 * r['acc_float']:>5.2f}% | {100 * r['acc_int8']:>5.2f}% | "
            f"{r['caida_int8_pts']:>+6.2f} | {nivs:<14} | {r['score']:>6.4f}"
        )
    print("=" * 122)


# ---------------------------------------------------------------------------
# 4. Flujo principal del Paso 4
# ---------------------------------------------------------------------------

def main() -> int:
    evaluar.fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--solo-estatico",
        action="store_true",
        help="Verifica desglose, cotas físicas (.espdl/RAM/MACs) y escalera de poda sin entrenar.",
    )
    ap.add_argument(
        "--topologia",
        choices=list(ESPACIO_TOPOLOGIAS.keys()),
        default=None,
        help="Opcional: fija la topología y saltea el Micro-NAS inicial.",
    )
    ap.add_argument("--epocas-nas", type=int, default=35, help="Épocas por candidato en Micro-NAS.")
    ap.add_argument("--epocas-semilla", type=int, default=200, help="Épocas de la semilla agrandada (1.35x).")
    ap.add_argument("--epocas-ft", type=int, default=40, help="Épocas de fine-tuning tras cada poda.")
    ap.add_argument("--lr-scratch", type=float, default=0.1)
    ap.add_argument("--lr-ft", type=float, default=0.03)
    ap.add_argument("--wd", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--calib-imgs", type=int, default=640, help="Imágenes de train para medir E[|A|].")
    ap.add_argument("--kd-alpha", type=float, default=0.5, help="Peso KD suave (script02.py CIFAR-100).")
    ap.add_argument("--kd-T", type=float, default=2.0, help="Temperatura KD suave (script02.py CIFAR-100).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device-val", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    # 0. Verificación física inicial de las 4 topologías a escala Plata (1.00x)
    torch.manual_seed(args.seed)
    calib_rapida = [torch.randn(32, 3, 32, 32), torch.randn(32, 3, 32, 32)]
    perfiles_base = [
        perfilar_topologia_base(nom, meta["cfg"], calib_rapida)
        for nom, meta in ESPACIO_TOPOLOGIAS.items()
    ]

    print("\n=== Chequeo físico de las 4 topologías base (escala Plata = 1.00x) ===")
    print(f"{'Topología':<20} | {'Capas':>5} | {'Paráms':>8} | {'.espdl':>9} | {'RAM':>8} | {'MACs':>7} | {'Score':>7} | {'Plata'}")
    print("-" * 88)
    for p in perfiles_base:
        ok_str = "OK" if p["cumple_fisico_plata"] else "EXCEDE"
        print(
            f"{p['nombre']:<20} | {p['capas_con_peso']:>5d} | {p['parametros']:>8,d} | "
            f"{evaluar.kb(p['pesos_bytes']):>9} | {evaluar.kb(p['pico_activaciones_bytes']):>8} | "
            f"{p['macs'] / 1e6:>5.2f} M | {p['score_est']:>7.4f} | {ok_str}"
        )

    if any(not p["cumple_fisico_plata"] for p in perfiles_base):
        raise RuntimeError("Alguna topología base 1.00x excede las cotas físicas de Plata.")

    if args.solo_estatico:
        imprimir_desglose(
            "dws_8x8_profunda (1.00x)",
            desglosar_por_etapa(modelos.construir(ESPACIO_TOPOLOGIAS["dws_8x8_profunda"]["cfg"])),
        )
        print("\n=== Proyección estática de la escalera de poda (ejemplo: dws_8x8_profunda) ===")
        cfg_ref = ESPACIO_TOPOLOGIAS["dws_8x8_profunda"]["cfg"]
        for nombre_esc, fac, m_stem in [("semilla", *FACTOR_SEMILLA)] + ESCALONES_PODA:
            est_e = medir_estatico(modelos.construir(escalar_cfg_separable(cfg_ref, fac, m_stem)))
            print(
                f"  {nombre_esc:<14} (x{fac:.2f}, stem<={m_stem:2d}) -> "
                f"Paráms: {est_e['parametros']:>7,d} | "
                f"RAM: {evaluar.kb(est_e['pico_activaciones_bytes']):>7} | "
                f"MACs: {est_e['macs'] / 1e6:>5.2f} M"
            )
        return 0

    # Carga de datos en GPU (respetando val[:512] calibración vs val[512:] selección)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDispositivo de entrenamiento: {dev}")
    d = datos.cargar_splits()
    xtr = datos.normalizar(d["train"][0].to(dev))
    ytr = d["train"][1].to(dev)
    xva_eval = datos.normalizar(d["val"][0][evaluar.N_CALIB:].to(dev))
    yva_eval = d["val"][1][evaluar.N_CALIB:].to(dev)
    x_calib_poda = xtr[:args.calib_imgs]

    todos_los_modelos: list[tuple[str, dict]] = []
    resumen_nas_log: list[dict] = []

    # -----------------------------------------------------------------------
    # Etapa 1: Micro-NAS corto (4 topologías x 35 épocas CE, validadas en INT8)
    # -----------------------------------------------------------------------
    if args.topologia is not None:
        topologia_elegida = args.topologia
        print(f"\nTopología fijada manualmente (--topologia): {topologia_elegida}")
    else:
        print(
            f"\n=== Etapa 1: Micro-NAS de topología separable "
            f"({len(ESPACIO_TOPOLOGIAS)} candidatos x {args.epocas_nas} épocas CE) ==="
        )
        for idx, (nom_topo, meta) in enumerate(ESPACIO_TOPOLOGIAS.items(), start=1):
            etiq_nas = f"paso04_nas_{nom_topo}"
            print(f"\n[{idx}/{len(ESPACIO_TOPOLOGIAS)}] {etiq_nas} — {meta['descripcion']}")
            torch.manual_seed(args.seed)
            mod_cand = modelos.construir(meta["cfg"])
            mejor_sd, mejor_val, hist_nas = entrenar_modelo(
                modelo=mod_cand,
                xtr=xtr,
                ytr=ytr,
                xva=xva_eval,
                yva=yva_eval,
                epocas=args.epocas_nas,
                lr=args.lr_scratch,
                wd=args.wd,
                bs=args.bs,
                teacher=None,
                alpha=0.0,
                prefijo=etiq_nas,
            )
            _, res_nas = guardar_validar_y_registrar(
                etiqueta=etiq_nas,
                topologia=nom_topo,
                cfg=meta["cfg"],
                mejor_sd=mejor_sd,
                mejor_val_float=mejor_val,
                device_val=args.device_val,
                extra={"etapa_paso04": "1_micro_nas", "epocas": args.epocas_nas, "kd_alpha": 0.0},
            )
            todos_los_modelos.append((etiq_nas, res_nas))
            resumen_nas_log.append({"etiqueta": etiq_nas, "historia": hist_nas, "validacion_int8": res_nas})

        accs_nas = [m["validacion_int8"]["acc_int8"] for m in resumen_nas_log]
        scores_nas = [m["validacion_int8"]["score"] for m in resumen_nas_log]
        pareto_idx = pareto_front(accs_nas, scores_nas)
        pareto_etiquetas = [resumen_nas_log[i]["etiqueta"] for i in pareto_idx]

        mejor_nas = max(resumen_nas_log, key=lambda m: m["validacion_int8"]["acc_int8"])
        topologia_elegida = mejor_nas["validacion_int8"]["topologia"]

        print(f"\n★ Frente de Pareto Micro-NAS (Acc INT8 vs Score): {pareto_etiquetas}")
        print(
            f"★ Topología ganadora seleccionada para agrandar y podar: '{topologia_elegida}' "
            f"(Acc INT8 {100 * mejor_nas['validacion_int8']['acc_int8']:.2f}% en {args.epocas_nas} épocas)"
        )

    cfg_base_ganadora = ESPACIO_TOPOLOGIAS[topologia_elegida]["cfg"]
    imprimir_desglose(
        f"{topologia_elegida} (escala base 1.00x)",
        desglosar_por_etapa(modelos.construir(cfg_base_ganadora)),
    )

    # -----------------------------------------------------------------------
    # Etapa 2: Entrenar semilla separable agrandada (1.35x, 200 épocas CE)
    # -----------------------------------------------------------------------
    cfg_semilla = escalar_cfg_separable(cfg_base_ganadora, *FACTOR_SEMILLA)
    etiq_semilla = "paso04_semilla"
    print(
        f"\n=== Etapa 2: Entrenamiento de semilla separable agrandada '{etiq_semilla}' "
        f"(topología={topologia_elegida}, escala=1.35x, {args.epocas_semilla} épocas CE) ==="
    )
    torch.manual_seed(args.seed)
    mod_semilla_init = modelos.construir(cfg_semilla)
    sd_semilla, val_semilla, hist_semilla = entrenar_modelo(
        modelo=mod_semilla_init,
        xtr=xtr,
        ytr=ytr,
        xva=xva_eval,
        yva=yva_eval,
        epocas=args.epocas_semilla,
        lr=args.lr_scratch,
        wd=args.wd,
        bs=args.bs,
        teacher=None,
        alpha=0.0,
        prefijo=etiq_semilla,
    )
    mod_semilla, res_semilla = guardar_validar_y_registrar(
        etiqueta=etiq_semilla,
        topologia=topologia_elegida,
        cfg=cfg_semilla,
        mejor_sd=sd_semilla,
        mejor_val_float=val_semilla,
        device_val=args.device_val,
        extra={"etapa_paso04": "2_semilla_agrandada", "factor_escala": FACTOR_SEMILLA[0], "kd_alpha": 0.0},
    )
    todos_los_modelos.append((etiq_semilla, res_semilla))

    # -----------------------------------------------------------------------
    # Etapa 3: Escalera de poda estructurada iterativa + Fine-Tuning (CE)
    # -----------------------------------------------------------------------
    print(
        f"\n=== Etapa 3: Poda estructurada iterativa + FT ({len(ESCALONES_PODA)} escalones x "
        f"{args.epocas_ft} épocas CE, lr={args.lr_ft}) ==="
    )
    mod_actual = mod_semilla
    cfg_actual = cfg_semilla
    logs_escalones: list[dict] = []

    # Guardaremos el punto exacto recién podado a 1.00x (antes de su FT) para la ablación limpia de KD en Etapa 4
    cfg_iter2_plata: dict = {}
    sd_iter2_recien_podado: dict[str, torch.Tensor] = {}
    acc_iter2_post_poda: float = 0.0

    for sufijo, factor_dest, max_stem_dest in ESCALONES_PODA:
        etiq_esc = f"paso04_{sufijo}"
        cfg_dest = escalar_cfg_separable(cfg_base_ganadora, factor_dest, max_stem_dest)

        mod_podado, canales_elegidos = podar_red_separable(
            modelo_origen=mod_actual.to(dev),
            cfg_origen=cfg_actual,
            cfg_destino=cfg_dest,
            x_calib=x_calib_poda,
            bs=args.bs,
        )
        acc_post_poda = evaluar_torch(mod_podado.to(dev), xva_eval, yva_eval)

        if sufijo == "iter2_plata":
            cfg_iter2_plata = cfg_dest
            sd_iter2_recien_podado = {k: v.detach().cpu().clone() for k, v in mod_podado.cpu().state_dict().items()}
            acc_iter2_post_poda = acc_post_poda

        est_dest = medir_estatico(mod_podado)
        print(
            f"\n--- [{etiq_esc}] Poda a factor={factor_dest:.2f} | "
            f"canales={canales_elegidos} ---"
        )
        print(
            f"Estático -> Paráms: {est_dest['parametros']:,} | "
            f"RAM: {evaluar.kb(est_dest['pico_activaciones_bytes'])} | "
            f"MACs: {est_dest['macs'] / 1e6:.2f} M | "
            f"val[512:] recién podado (sin FT): {100 * acc_post_poda:.2f}%"
        )

        torch.manual_seed(args.seed)
        sd_ft, mejor_val_ft, hist_ft = entrenar_modelo(
            modelo=mod_podado,
            xtr=xtr,
            ytr=ytr,
            xva=xva_eval,
            yva=yva_eval,
            epocas=args.epocas_ft,
            lr=args.lr_ft,
            wd=args.wd,
            bs=args.bs,
            teacher=None,
            alpha=0.0,
            prefijo=etiq_esc,
        )
        mod_actual, res_esc = guardar_validar_y_registrar(
            etiqueta=etiq_esc,
            topologia=topologia_elegida,
            cfg=cfg_dest,
            mejor_sd=sd_ft,
            mejor_val_float=mejor_val_ft,
            device_val=args.device_val,
            extra={
                "etapa_paso04": "3_poda_iterativa_ce",
                "factor_escala": factor_dest,
                "acc_post_poda_sin_ft": round(acc_post_poda, 6),
                "kd_alpha": 0.0,
            },
        )
        cfg_actual = cfg_dest
        todos_los_modelos.append((etiq_esc, res_esc))
        logs_escalones.append(
            {
                "etiqueta": etiq_esc,
                "factor": factor_dest,
                "canales": canales_elegidos,
                "acc_post_poda_sin_ft": round(acc_post_poda, 6),
                "historia": hist_ft,
                "validacion_int8": res_esc,
            }
        )

    # -----------------------------------------------------------------------
    # Etapa 4: Comparación controlada de KD suave sobre iter2_plata (1.00x)
    #          Mismo modelo recién podado, mismas épocas/LR/semilla que CE.
    # -----------------------------------------------------------------------
    print(
        f"\n=== Etapa 4: Ablación controlada de KD suave (T={args.kd_T}, alpha={args.kd_alpha}) "
        f"sobre iter2_plata ({args.epocas_ft} épocas, mismo punto de partida) ==="
    )
    ck_r56 = torch.load(TP_DIR / "baseline_resnet56.pth", map_location=dev)
    teacher_r56 = modelos.construir(ck_r56["cfg"]).to(dev)
    teacher_r56.load_state_dict(ck_r56["state_dict"])
    teacher_r56.eval()

    teacher_ta = modelos.construir(cfg_semilla).to(dev)
    teacher_ta.load_state_dict(mod_semilla.state_dict())
    teacher_ta.eval()

    logs_kd: list[dict] = []
    for sufijo_kd, nombre_profesor, mod_profesor in [
        ("kd_ta", "paso04_semilla (Teacher Assistant 1.35x)", teacher_ta),
        ("kd_r56", "baseline_resnet56.pth", teacher_r56),
    ]:
        etiq_kd = f"paso04_iter2_plata_{sufijo_kd}"
        print(f"\n--- [{etiq_kd}] Profesor: {nombre_profesor} (T={args.kd_T}, alpha={args.kd_alpha}) ---")

        mod_alumno = modelos.construir(cfg_iter2_plata)
        mod_alumno.load_state_dict(sd_iter2_recien_podado)

        torch.manual_seed(args.seed)
        sd_kd, mejor_val_kd, hist_kd = entrenar_modelo(
            modelo=mod_alumno,
            xtr=xtr,
            ytr=ytr,
            xva=xva_eval,
            yva=yva_eval,
            epocas=args.epocas_ft,
            lr=args.lr_ft,
            wd=args.wd,
            bs=args.bs,
            teacher=mod_profesor,
            alpha=args.kd_alpha,
            T=args.kd_T,
            prefijo=etiq_kd,
        )
        _, res_kd = guardar_validar_y_registrar(
            etiqueta=etiq_kd,
            topologia=topologia_elegida,
            cfg=cfg_iter2_plata,
            mejor_sd=sd_kd,
            mejor_val_float=mejor_val_kd,
            device_val=args.device_val,
            extra={
                "etapa_paso04": "4_ablacion_kd_plata",
                "factor_escala": 1.00,
                "acc_post_poda_sin_ft": round(acc_iter2_post_poda, 6),
                "kd_alpha": args.kd_alpha,
                "kd_T": args.kd_T,
                "teacher": nombre_profesor,
            },
        )
        todos_los_modelos.append((etiq_kd, res_kd))
        logs_kd.append(
            {
                "etiqueta": etiq_kd,
                "teacher": nombre_profesor,
                "historia": hist_kd,
                "validacion_int8": res_kd,
            }
        )

    # -----------------------------------------------------------------------
    # Resumen consolidado final y volcado de log completo
    # -----------------------------------------------------------------------
    imprimir_tabla_bitacora(todos_los_modelos)

    ruta_log = SALIDAS_DIR / "paso04_arquitectura_plata.log.json"
    ruta_log.write_text(
        json.dumps(
            {
                "args": {k: str(v) for k, v in vars(args).items()},
                "perfiles_fisicos_base": perfiles_base,
                "micro_nas": resumen_nas_log,
                "topologia_elegida": topologia_elegida,
                "semilla": {"historia": hist_semilla, "validacion_int8": res_semilla},
                "escalones_poda_ce": logs_escalones,
                "ablacion_kd_iter2_plata": logs_kd,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nLog integral del Paso 4 guardado en: {ruta_log.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())