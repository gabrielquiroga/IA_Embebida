"""
Paso 6 — Mitigación de Pérdida en INT8 y Blindaje de Márgenes (ReLU6 + KD suave + QAT torchao).

Ejecuta dos líneas complementarias sobre val[512:] (CPU INT8) y registra cada modelo en historial.json:
  Línea 1 (sobre ganadores previos de Plata, Competencia y Oro):
    1. paso06_plata_qat          : QAT precondicionado (10 ep, ReLU intacta -> 109.8 KB, score=0.0699)
    2. paso06_plata_relu6_kd     : ReLU6 + 60 ep FT KD suave (T=2.0, alpha=0.5, ResNet-56 -> 125.9 KB)
    3. paso06_plata_relu6_qat    : QAT precondicionado (10 ep) sobre paso06_plata_relu6_kd
    4. paso06_comp_a_relu6_kd    : ReLU6 + 60 ep FT KD suave sobre iter3_comp_a (0.85x -> 103.5 KB, score=0.0636)
    5. paso06_comp_a_relu6_qat   : QAT precondicionado (10 ep) sobre paso06_comp_a_relu6_kd
    6. paso06_oro62_qat          : QAT precondicionado (10 ep, ReLU intacta -> 59.7 KB, score=0.0367)

  Línea 2 (rescate de hibrida_dws_ir_8x8 si Plata en Línea 1 no alcanza --umbral-linea2):
    7. paso06_hibrida_relu6_kd   : Híbrida DWS+InvRes con ReLU6 desde cero (200 ep KD suave -> 122.1 KB)
    8. paso06_hibrida_relu6_qat  : QAT precondicionado (10 ep) sobre paso06_hibrida_relu6_kd

Uso:
    # Verificación física rápida en WSL sin entrenar ni requerir torchao (~12 s):
    PYTHONHASHSEED=0 uv run python solucion/paso06_mitigacion_int8.py --solo-estatico

    # Corrida completa en Colab Pro GPU (~12 min Línea 1; ~27 min si se activa Línea 2):
    uv pip install --no-deps "torchao>=0.17.0"
    PYTHONHASHSEED=0 uv run --no-sync python solucion/paso06_mitigacion_int8.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import time
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

TP_DIR = Path(__file__).resolve().parents[1]
SOLUCION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TP_DIR))
sys.path.insert(0, str(SOLUCION_DIR))

import datos  # noqa: E402
import evaluar  # noqa: E402
import modelos  # noqa: E402
from paso01_diagnostico import (  # noqa: E402
    SALIDAS_DIR,
    imprimir_resumen_val,
    medir_estatico,
    registrar_historial,
    validar_int8_en_val,
)
from paso02_pruning import (  # noqa: E402
    entrenar_modelo,
    evaluar_torch,
)
from paso04_arquitectura_plata import (  # noqa: E402
    ESPACIO_TOPOLOGIAS,
    escalar_cfg_separable,
)
from paso05_arquitectura_oro import ESCALON_ORO_62  # noqa: E402

_, PLATA_PESOS_MAX, PLATA_RAM_MAX, PLATA_MACS_MAX, _ = next(
    niv for niv in evaluar.NIVELES if niv[0].lower() == "plata"
)


# ---------------------------------------------------------------------------
# 1. Configuración de activaciones (ReLU vs ReLU6) y perfilado físico
# ---------------------------------------------------------------------------

def configurar_activaciones(mod: nn.Module, relu6: bool, inplace: bool = True) -> nn.Module:
    """Reemplaza recursivamente nn.ReLU / nn.ReLU6 sin alterar pesos ni BatchNorm."""
    for nombre, hijo in list(mod.named_children()):
        if isinstance(hijo, (nn.ReLU, nn.ReLU6)):
            nueva = nn.ReLU6(inplace=inplace) if relu6 else nn.ReLU(inplace=inplace)
            setattr(mod, nombre, nueva)
        else:
            configurar_activaciones(hijo, relu6=relu6, inplace=inplace)
    return mod


def construir_red(cfg: dict, relu6: bool = False, inplace: bool = True) -> modelos.Red:
    red = modelos.construir(cfg)
    configurar_activaciones(red, relu6=relu6, inplace=inplace)
    return red


def perfilar_candidato(
    nombre: str,
    cfg: dict,
    relu6: bool,
    calib_rapida: list[torch.Tensor],
) -> dict:
    """Mide parámetros, capas, RAM, MACs y bytes reales .espdl para ReLU o ReLU6."""
    modelo = construir_red(cfg, relu6=relu6, inplace=True)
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
        "activacion": "ReLU6" if relu6 else "ReLU",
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


# ---------------------------------------------------------------------------
# 2. QAT precondicionado con torchao (PT2E) + strip a grafo float limpio
#    (mismo patrón que ejemplos/esp32-pipelines/scripts/script04b-quantize-torchao.py)
# ---------------------------------------------------------------------------

def _importar_torchao_pt2e():
    try:
        from torchao.quantization.pt2e import allow_exported_model_train_eval
        from torchao.quantization.pt2e.quantize_pt2e import prepare_qat_pt2e
        from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
            X86InductorQuantizer,
            get_default_x86_inductor_quantization_config,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "No se encontró `torchao`. En Colab instalalo sin tocar uv.lock con:\n"
            '  uv pip install --no-deps "torchao>=0.17.0"\n'
            "y ejecutá este script con `uv run --no-sync python solucion/paso06_mitigacion_int8.py`."
        ) from exc
    return (
        allow_exported_model_train_eval,
        prepare_qat_pt2e,
        X86InductorQuantizer,
        get_default_x86_inductor_quantization_config,
    )


def _contar_observadores_fq(mod: nn.Module) -> int:
    return sum(1 for m in mod.modules() if hasattr(m, "fake_quant_enabled"))


def preparar_qat_pt2e(
    modelo_origen: nn.Module,
    dev: torch.device,
) -> tuple[nn.Module, int, torch.device]:
    """
    Exporta con torch.export (dimensión de batch dinámica) e inserta nodos fake-quant
    mediante prepare_qat_pt2e. Si X86InductorQuantizer exige anotar sobre tensores CPU,
    prepara el grafo en CPU y luego traslada el módulo resultante a `dev`.
    """
    (
        allow_exported_model_train_eval,
        prepare_qat_pt2e,
        X86InductorQuantizer,
        get_default_x86_inductor_quantization_config,
    ) = _importar_torchao_pt2e()

    def _construir_en(dispositivo: torch.device) -> nn.Module:
        copia = copy.deepcopy(modelo_origen).cpu().float()
        # Evitar ops in-place (relu_/hardtanh_) para que PT2E fusione Conv+BN+Act limpiamente
        for sub in copia.modules():
            if isinstance(sub, (nn.ReLU, nn.ReLU6)):
                sub.inplace = False
        copia = copia.to(dispositivo)
        copia.train()
        ejemplo = torch.zeros(4, 3, 32, 32, device=dispositivo, dtype=torch.float32)
        dim_batch = Dim("batch", min=1, max=4096)
        exportado = torch.export.export(
            copia,
            (ejemplo,),
            dynamic_shapes=({0: dim_batch},),
            strict=False,
        ).module()
        quantizer = X86InductorQuantizer().set_global(
            get_default_x86_inductor_quantization_config(is_qat=True)
        )
        prep = prepare_qat_pt2e(exportado, quantizer)
        allow_exported_model_train_eval(prep)
        return prep

    preparado: nn.Module | None = None
    if dev.type == "cuda":
        try:
            cand = _construir_en(dev)
            if _contar_observadores_fq(cand) > 0:
                preparado = cand
        except Exception:
            preparado = None

    if preparado is None:
        preparado = _construir_en(torch.device("cpu"))
        if dev.type == "cuda":
            try:
                preparado = preparado.to(dev)
                preparado.train()
                with torch.no_grad():
                    preparado(torch.zeros(2, 3, 32, 32, device=dev, dtype=torch.float32))
                dev_efectivo = dev
            except Exception:
                preparado = preparado.cpu()
                dev_efectivo = torch.device("cpu")
        else:
            dev_efectivo = torch.device("cpu")
    else:
        dev_efectivo = dev

    n_fq = _contar_observadores_fq(preparado)
    if n_fq == 0:
        raise RuntimeError("prepare_qat_pt2e no insertó ningún observador fake-quant.")
    return preparado, n_fq, dev_efectivo


@torch.no_grad()
def evaluar_fp32(modelo: nn.Module, x: torch.Tensor, y: torch.Tensor, dev: torch.device, bs: int = 1000) -> float:
    """Evaluación en FP32 puro (los nodos fake-quant de PT2E requieren tensores float32)."""
    modelo.eval()
    ok = 0
    for xb, yb in datos.batches(x, y, bs, shuffle=False):
        xb_f = xb.to(dev, dtype=torch.float32).contiguous()
        yb_d = yb.to(dev)
        ok += (modelo(xb_f).argmax(1) == yb_d).sum().item()
    return ok / len(x)


def entrenar_qat_pt2e(
    modelo_origen: nn.Module,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xva: torch.Tensor,
    yva: torch.Tensor,
    epocas: int = 10,
    lr: float = 1e-4,
    bs: int = 128,
    teacher: nn.Module | None = None,
    alpha: float = 0.5,
    T: float = 2.0,
    prefijo: str = "qat",
) -> tuple[dict[str, torch.Tensor], float, int, list[dict]]:
    """
    Ajuste fino QAT con fake-quant activo (Adam lr=1e-4, igual que script04b-quantize-torchao.py,
    acompañado de decaimiento coseno suave y KD opcional en FP32) y selección de mejor época en val[512:].
    """
    claves_limpias = set(modelo_origen.state_dict().keys())
    dev_preferido = xtr.device
    preparado, n_fq, dev_qat = preparar_qat_pt2e(modelo_origen, dev_preferido)

    prof_qat = teacher.to(dev_qat).float().eval() if (teacher is not None and alpha > 0.0) else None
    opt = torch.optim.Adam(preparado.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epocas, 1), eta_min=lr * 0.05)

    print(f"  [{prefijo}] Grafo PT2E listo ({n_fq} observadores fake-quant activos en device={dev_qat})")

    historia: list[dict] = []
    mejor_val = -1.0
    mejor_epoca = 0
    mejor_sd: dict[str, torch.Tensor] = {}
    t0 = time.time()

    for ep in range(1, epocas + 1):
        preparado.train()
        for xb, yb in datos.batches(xtr, ytr, bs, shuffle=True):
            xb_aug = datos.augment(xb.to(dev_qat)).float().contiguous()
            yb_d = yb.to(dev_qat)

            s = preparado(xb_aug)
            loss = F.cross_entropy(s, yb_d)
            if prof_qat is not None:
                with torch.no_grad():
                    t = prof_qat(xb_aug)
                kd = F.kl_div(
                    F.log_softmax(s / T, dim=1),
                    F.softmax(t / T, dim=1),
                    reduction="batchmean",
                ) * (T ** 2)
                loss = alpha * kd + (1.0 - alpha) * loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        acc_fq = evaluar_fp32(preparado, xva, yva, dev=dev_qat)
        if acc_fq > mejor_val:
            mejor_val = acc_fq
            mejor_epoca = ep
            sd_actual = preparado.state_dict()
            mejor_sd = {k: sd_actual[k].detach().cpu().clone() for k in claves_limpias if k in sd_actual}

        if ep == 1 or ep % 2 == 0 or ep == epocas:
            historia.append({"epoca": ep, "val_fq_512_rest": round(acc_fq, 6), "seg": round(time.time() - t0, 1)})
            print(
                f"[{prefijo}] ep {ep:2d}/{epocas} | val[512:] fake-quant {100 * acc_fq:5.2f}% "
                f"(mejor {100 * mejor_val:5.2f}% en ep {mejor_epoca}) | {time.time() - t0:4.0f}s",
                flush=True,
            )

    return mejor_sd, mejor_val, n_fq, historia


def strip_qat_pt2e(mejor_sd: dict[str, torch.Tensor], cfg: dict, relu6: bool) -> modelos.Red:
    """Vuelca los pesos entrenados con QAT a una instancia limpia de modelos.Red."""
    limpio = construir_red(cfg, relu6=relu6, inplace=True)
    res = limpio.load_state_dict(mejor_sd, strict=False)
    if res.missing_keys:
        raise RuntimeError(f"Strip QAT incompleto; faltan claves: {res.missing_keys}")
    return limpio


# ---------------------------------------------------------------------------
# 3. Guardado, validación en val[512:] (CPU) y registro obligatorio (Regla 6)
# ---------------------------------------------------------------------------

def guardar_validar_y_registrar(
    etiqueta: str,
    topologia: str,
    cfg: dict,
    relu6: bool,
    mejor_sd: dict[str, torch.Tensor],
    mejor_val_train: float,
    device_val: str,
    extra: dict | None = None,
) -> tuple[modelos.Red, dict]:
    SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
    modelo_limpio = strip_qat_pt2e(mejor_sd, cfg=cfg, relu6=relu6)

    ruta_pth = SALIDAS_DIR / f"{etiqueta}.pth"
    ruta_onnx = SALIDAS_DIR / f"{etiqueta}.onnx"

    torch.save(
        {
            "etiqueta": etiqueta,
            "topologia": topologia,
            "cfg": cfg,
            "relu6": relu6,
            "state_dict": modelo_limpio.state_dict(),
        },
        ruta_pth,
    )
    modelos.exportar_onnx(modelo_limpio, ruta_onnx)

    res_val = validar_int8_en_val(ruta_onnx, device=device_val)
    res_val["topologia"] = topologia
    res_val["activacion"] = "ReLU6" if relu6 else "ReLU"
    res_val["mejor_val_train"] = round(mejor_val_train, 6)
    if extra:
        res_val.update(extra)

    imprimir_resumen_val(res_val)
    registrar_historial(etiqueta=etiqueta, paso="paso06_mitigacion_int8", resultado=res_val)
    return modelo_limpio, res_val


def imprimir_tabla_paso06(registros: list[tuple[str, dict]]) -> None:
    print("\n" + "=" * 128)
    print("RESUMEN CONSOLIDADO DEL PASO 6 (formato tabla BITACORA.md — todos evaluados en val[512:])")
    print(
        f"{'Etiqueta':<28} | {'Act':<5} | {'Capas':>5} | {'Paráms':>8} | {'Pesos .espdl':>18} | "
        f"{'RAM':>7} | {'MACs':>7} | {'Float':>6} | {'INT8':>6} | {'Caída':>7} | {'Niveles (val)':<14} | {'Score':>6}"
    )
    print("-" * 128)
    for etiq, r in registros:
        nivs = ", ".join(r["niveles_en_val"]) if r["niveles_en_val"] else "ninguno"
        espdl_str = f"{evaluar.kb(r['pesos_bytes'])} ({r['pesos_bytes']:,}B)"
        act_str = r.get("activacion", "ReLU")
        print(
            f"{etiq:<28} | {act_str:<5} | {r['capas_con_peso']:>5d} | {r['parametros']:>8,d} | "
            f"{espdl_str:>18} | {evaluar.kb(r['pico_activaciones_bytes']):>7} | "
            f"{r['macs'] / 1e6:>5.2f}M | {100 * r['acc_float']:>5.2f}% | "
            f"{100 * r['acc_int8']:>5.2f}% | {r['caida_int8_pts']:>+6.2f} | {nivs:<14} | {r['score']:>6.4f}"
        )
    print("=" * 128)


# ---------------------------------------------------------------------------
# 4. Flujo principal del Paso 6
# ---------------------------------------------------------------------------

def main() -> int:
    evaluar.fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--solo-estatico",
        action="store_true",
        help="Verifica el impacto físico exacto (ReLU vs ReLU6 en .espdl/RAM/MACs/Score) sin entrenar.",
    )
    ap.add_argument("--plata-pth", type=Path, default=SALIDAS_DIR / "paso04_iter2_plata_kd_r56.pth")
    ap.add_argument("--comp-a-pth", type=Path, default=SALIDAS_DIR / "paso04_iter3_comp_a.pth")
    ap.add_argument("--oro-pth", type=Path, default=SALIDAS_DIR / "paso05_scratch_oro62_kd_suave.pth")
    ap.add_argument("--epocas-ft-relu6", type=int, default=60, help="Épocas de FT con KD suave al pasar a ReLU6.")
    ap.add_argument("--lr-ft-relu6", type=float, default=0.02)
    ap.add_argument("--epocas-qat", type=int, default=10, help="Épocas de QAT precondicionado con torchao.")
    ap.add_argument("--lr-qat", type=float, default=1e-4, help="Learning rate (Adam) para QAT precondicionado.")
    ap.add_argument("--epocas-hibrida", type=int, default=200, help="Épocas desde cero para hibrida_dws_ir_8x8.")
    ap.add_argument("--lr-hibrida", type=float, default=0.1)
    ap.add_argument(
        "--umbral-linea2",
        type=float,
        default=0.645,
        help="Si ningún modelo Plata de Línea 1 alcanza esta acc_int8 en val[512:], ejecuta Línea 2.",
    )
    ap.add_argument("--forzar-linea2", action="store_true", help="Ejecutar Línea 2 aunque Línea 1 supere el umbral.")
    ap.add_argument("--omitir-linea2", action="store_true", help="No ejecutar Línea 2 bajo ninguna condición.")
    ap.add_argument("--alpha-kd", type=float, default=0.5)
    ap.add_argument("--T-kd", type=float, default=2.0)
    ap.add_argument("--wd", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device-val", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    cfg_dws_plata = ESPACIO_TOPOLOGIAS["dws_4x4_ancha"]["cfg"]
    cfg_dws_comp_a = escalar_cfg_separable(cfg_dws_plata, 0.85, 14)
    cfg_dws_oro62 = escalar_cfg_separable(cfg_dws_plata, *ESCALON_ORO_62)
    cfg_hibrida = ESPACIO_TOPOLOGIAS["hibrida_dws_ir_8x8"]["cfg"]

    torch.manual_seed(args.seed)
    calib_rapida = [torch.randn(32, 3, 32, 32), torch.randn(32, 3, 32, 32)]
    perfiles = [
        perfilar_candidato("plata_1.00x (ReLU)", cfg_dws_plata, False, calib_rapida),
        perfilar_candidato("plata_1.00x (ReLU6)", cfg_dws_plata, True, calib_rapida),
        perfilar_candidato("comp_a_0.85x (ReLU6)", cfg_dws_comp_a, True, calib_rapida),
        perfilar_candidato("oro_0.62x (ReLU)", cfg_dws_oro62, False, calib_rapida),
        perfilar_candidato("oro_0.62x (ReLU6)", cfg_dws_oro62, True, calib_rapida),
        perfilar_candidato("hibrida_1.00x (ReLU6)", cfg_hibrida, True, calib_rapida),
    ]

    print(
        f"\n=== Chequeo físico ReLU vs ReLU6 (tope Plata <= {evaluar.kb(PLATA_PESOS_MAX)} .espdl | "
        f"<= {evaluar.kb(PLATA_RAM_MAX)} RAM | <= {PLATA_MACS_MAX / 1e6:.1f} M MACs) ==="
    )
    print(
        f"{'Candidato':<23} | {'Act':<5} | {'Capas':>5} | {'Paráms':>7} | "
        f"{'.espdl':>18} | {'RAM':>8} | {'MACs':>7} | {'Score':>7} | {'Niveles físicos'}"
    )
    print("-" * 112)
    for p in perfiles:
        espdl_s = f"{evaluar.kb(p['pesos_bytes'])} ({p['pesos_bytes']:,}B)"
        nivs_f = ", ".join(p["niveles_fisicos"]) or "ninguno"
        print(
            f"{p['nombre']:<23} | {p['activacion']:<5} | {p['capas_con_peso']:>5d} | {p['parametros']:>7,d} | "
            f"{espdl_s:>18} | {evaluar.kb(p['pico_activaciones_bytes']):>8} | "
            f"{p['macs'] / 1e6:>5.2f} M | {p['score_est']:>7.4f} | {nivs_f}"
        )

    if args.solo_estatico:
        return 0

    for ruta_req in (args.plata_pth, args.comp_a_pth, args.oro_pth):
        if not ruta_req.exists():
            raise FileNotFoundError(f"No se encontró el checkpoint requerido: {ruta_req}")

    # Verificar desde el arranque que torchao esté disponible antes de invertir tiempo de GPU
    _importar_torchao_pt2e()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDispositivo de entrenamiento: {dev}")

    d = datos.cargar_splits()
    xtr = datos.normalizar(d["train"][0].to(dev))
    ytr = d["train"][1].to(dev)
    xva_eval = datos.normalizar(d["val"][0][evaluar.N_CALIB:].to(dev))
    yva_eval = d["val"][1][evaluar.N_CALIB:].to(dev)

    # Profesor para KD suave (baseline ResNet-56)
    ck_r56 = torch.load(TP_DIR / "baseline_resnet56.pth", map_location=dev)
    teacher_r56 = modelos.construir(ck_r56["cfg"]).to(dev)
    teacher_r56.load_state_dict(ck_r56["state_dict"])
    teacher_r56.eval()
    acc_r56 = evaluar_torch(teacher_r56, xva_eval, yva_eval)

    ck_plata = torch.load(args.plata_pth, map_location="cpu")
    ck_comp_a = torch.load(args.comp_a_pth, map_location="cpu")
    ck_oro = torch.load(args.oro_pth, map_location="cpu")

    print(
        f"Profesor KD (baseline_resnet56.pth): val[512:] float = {100 * acc_r56:.2f}%\n"
        f"Checkpoints base cargados: {args.plata_pth.name}, {args.comp_a_pth.name}, {args.oro_pth.name}"
    )

    todos_los_modelos: list[tuple[str, dict]] = []
    logs_experimentos: list[dict] = []

    # -----------------------------------------------------------------------
    # LÍNEA 1: ReLU6 + FT KD suave + QAT precondicionado (torchao + strip)
    # -----------------------------------------------------------------------
    print("\n=== Línea 1: Mitigación INT8 sobre ganadores previos (Plata 1.00x, Comp A 0.85x y Oro 0.62x) ===")

    # [1/6] QAT puro sobre paso04_iter2_plata_kd_r56 manteniendo ReLU (conserva 109.8 KB y score=0.0699)
    etiq_1 = "paso06_plata_qat"
    print(f"\n--- [1] {etiq_1}: QAT puro (ReLU, {args.epocas_qat} ep, lr={args.lr_qat}) desde {args.plata_pth.name} ---")
    mod_plata_relu = construir_red(ck_plata["cfg"], relu6=False)
    mod_plata_relu.load_state_dict(ck_plata["state_dict"])
    torch.manual_seed(args.seed)
    sd_1, val_1, nfq_1, hist_1 = entrenar_qat_pt2e(
        modelo_origen=mod_plata_relu,
        xtr=xtr,
        ytr=ytr,
        xva=xva_eval,
        yva=yva_eval,
        epocas=args.epocas_qat,
        lr=args.lr_qat,
        bs=args.bs,
        teacher=teacher_r56,
        alpha=args.alpha_kd,
        T=args.T_kd,
        prefijo=etiq_1,
    )
    _, res_1 = guardar_validar_y_registrar(
        etiqueta=etiq_1,
        topologia=ck_plata.get("topologia", "dws_4x4_ancha"),
        cfg=ck_plata["cfg"],
        relu6=False,
        mejor_sd=sd_1,
        mejor_val_train=val_1,
        device_val=args.device_val,
        extra={"linea": "L1_plata_qat_relu", "origen": args.plata_pth.stem, "n_fake_quant": nfq_1},
    )
    todos_los_modelos.append((etiq_1, res_1))
    logs_experimentos.append({"etiqueta": etiq_1, "historia": hist_1, "validacion": res_1})

    # [2/6] ReLU -> ReLU6 + FT más largo con KD suave sobre Plata 1.00x
    etiq_2 = "paso06_plata_relu6_kd"
    print(
        f"\n--- [2] {etiq_2}: ReLU6 + FT KD suave ({args.epocas_ft_relu6} ep, lr={args.lr_ft_relu6}, "
        f"alpha={args.alpha_kd}, T={args.T_kd}) desde {args.plata_pth.name} ---"
    )
    mod_plata_r6 = construir_red(ck_plata["cfg"], relu6=True)
    mod_plata_r6.load_state_dict(ck_plata["state_dict"])
    acc_cambio_r6_plata = evaluar_torch(mod_plata_r6.to(dev), xva_eval, yva_eval)
    print(f"  val[512:] float inmediatamente tras acotar ReLU->ReLU6 (sin FT): {100 * acc_cambio_r6_plata:.2f}%")

    torch.manual_seed(args.seed)
    sd_2, val_2, hist_2 = entrenar_modelo(
        modelo=mod_plata_r6,
        xtr=xtr,
        ytr=ytr,
        xva=xva_eval,
        yva=yva_eval,
        epocas=args.epocas_ft_relu6,
        lr=args.lr_ft_relu6,
        wd=args.wd,
        bs=args.bs,
        teacher=teacher_r56,
        alpha=args.alpha_kd,
        T=args.T_kd,
        prefijo=etiq_2,
    )
    mod_plata_r6_ft, res_2 = guardar_validar_y_registrar(
        etiqueta=etiq_2,
        topologia=ck_plata.get("topologia", "dws_4x4_ancha"),
        cfg=ck_plata["cfg"],
        relu6=True,
        mejor_sd=sd_2,
        mejor_val_train=val_2,
        device_val=args.device_val,
        extra={
            "linea": "L1_plata_relu6_kd",
            "origen": args.plata_pth.stem,
            "acc_tras_clip_sin_ft": round(acc_cambio_r6_plata, 6),
        },
    )
    todos_los_modelos.append((etiq_2, res_2))
    logs_experimentos.append({"etiqueta": etiq_2, "historia": hist_2, "validacion": res_2})

    # [3/6] QAT precondicionado sobre paso06_plata_relu6_kd
    etiq_3 = "paso06_plata_relu6_qat"
    print(f"\n--- [3] {etiq_3}: QAT ({args.epocas_qat} ep, lr={args.lr_qat}) sobre {etiq_2} ---")
    torch.manual_seed(args.seed)
    sd_3, val_3, nfq_3, hist_3 = entrenar_qat_pt2e(
        modelo_origen=mod_plata_r6_ft,
        xtr=xtr,
        ytr=ytr,
        xva=xva_eval,
        yva=yva_eval,
        epocas=args.epocas_qat,
        lr=args.lr_qat,
        bs=args.bs,
        teacher=teacher_r56,
        alpha=args.alpha_kd,
        T=args.T_kd,
        prefijo=etiq_3,
    )
    _, res_3 = guardar_validar_y_registrar(
        etiqueta=etiq_3,
        topologia=ck_plata.get("topologia", "dws_4x4_ancha"),
        cfg=ck_plata["cfg"],
        relu6=True,
        mejor_sd=sd_3,
        mejor_val_train=val_3,
        device_val=args.device_val,
        extra={"linea": "L1_plata_relu6_qat", "origen": etiq_2, "n_fake_quant": nfq_3},
    )
    todos_los_modelos.append((etiq_3, res_3))
    logs_experimentos.append({"etiqueta": etiq_3, "historia": hist_3, "validacion": res_3})

    # [4/6] ReLU -> ReLU6 + FT KD suave sobre paso04_iter3_comp_a (0.85x, menor score=0.0636)
    etiq_4 = "paso06_comp_a_relu6_kd"
    print(
        f"\n--- [4] {etiq_4}: ReLU6 + FT KD suave ({args.epocas_ft_relu6} ep, lr={args.lr_ft_relu6}) "
        f"desde {args.comp_a_pth.name} (0.85x) ---"
    )
    mod_comp_r6 = construir_red(ck_comp_a["cfg"], relu6=True)
    mod_comp_r6.load_state_dict(ck_comp_a["state_dict"])
    acc_cambio_r6_comp = evaluar_torch(mod_comp_r6.to(dev), xva_eval, yva_eval)
    print(f"  val[512:] float inmediatamente tras acotar ReLU->ReLU6 (sin FT): {100 * acc_cambio_r6_comp:.2f}%")

    torch.manual_seed(args.seed)
    sd_4, val_4, hist_4 = entrenar_modelo(
        modelo=mod_comp_r6,
        xtr=xtr,
        ytr=ytr,
        xva=xva_eval,
        yva=yva_eval,
        epocas=args.epocas_ft_relu6,
        lr=args.lr_ft_relu6,
        wd=args.wd,
        bs=args.bs,
        teacher=teacher_r56,
        alpha=args.alpha_kd,
        T=args.T_kd,
        prefijo=etiq_4,
    )
    mod_comp_r6_ft, res_4 = guardar_validar_y_registrar(
        etiqueta=etiq_4,
        topologia=ck_comp_a.get("topologia", "dws_4x4_ancha"),
        cfg=ck_comp_a["cfg"],
        relu6=True,
        mejor_sd=sd_4,
        mejor_val_train=val_4,
        device_val=args.device_val,
        extra={
            "linea": "L1_comp_a_relu6_kd",
            "origen": args.comp_a_pth.stem,
            "acc_tras_clip_sin_ft": round(acc_cambio_r6_comp, 6),
        },
    )
    todos_los_modelos.append((etiq_4, res_4))
    logs_experimentos.append({"etiqueta": etiq_4, "historia": hist_4, "validacion": res_4})

    # [5/6] QAT precondicionado sobre paso06_comp_a_relu6_kd
    etiq_5 = "paso06_comp_a_relu6_qat"
    print(f"\n--- [5] {etiq_5}: QAT ({args.epocas_qat} ep, lr={args.lr_qat}) sobre {etiq_4} ---")
    torch.manual_seed(args.seed)
    sd_5, val_5, nfq_5, hist_5 = entrenar_qat_pt2e(
        modelo_origen=mod_comp_r6_ft,
        xtr=xtr,
        ytr=ytr,
        xva=xva_eval,
        yva=yva_eval,
        epocas=args.epocas_qat,
        lr=args.lr_qat,
        bs=args.bs,
        teacher=teacher_r56,
        alpha=args.alpha_kd,
        T=args.T_kd,
        prefijo=etiq_5,
    )
    _, res_5 = guardar_validar_y_registrar(
        etiqueta=etiq_5,
        topologia=ck_comp_a.get("topologia", "dws_4x4_ancha"),
        cfg=ck_comp_a["cfg"],
        relu6=True,
        mejor_sd=sd_5,
        mejor_val_train=val_5,
        device_val=args.device_val,
        extra={"linea": "L1_comp_a_relu6_qat", "origen": etiq_4, "n_fake_quant": nfq_5},
    )
    todos_los_modelos.append((etiq_5, res_5))
    logs_experimentos.append({"etiqueta": etiq_5, "historia": hist_5, "validacion": res_5})

    # [6/6] QAT puro sobre el campeón Oro (manteniendo ReLU para conservar 59.7 KB <= 64 KB)
    etiq_6 = "paso06_oro62_qat"
    print(f"\n--- [6] {etiq_6}: QAT puro en Oro (ReLU, {args.epocas_qat} ep) desde {args.oro_pth.name} ---")
    mod_oro_relu = construir_red(ck_oro["cfg"], relu6=False)
    mod_oro_relu.load_state_dict(ck_oro["state_dict"])
    torch.manual_seed(args.seed)
    sd_6, val_6, nfq_6, hist_6 = entrenar_qat_pt2e(
        modelo_origen=mod_oro_relu,
        xtr=xtr,
        ytr=ytr,
        xva=xva_eval,
        yva=yva_eval,
        epocas=args.epocas_qat,
        lr=args.lr_qat,
        bs=args.bs,
        teacher=teacher_r56,
        alpha=args.alpha_kd,
        T=args.T_kd,
        prefijo=etiq_6,
    )
    _, res_6 = guardar_validar_y_registrar(
        etiqueta=etiq_6,
        topologia=ck_oro.get("topologia", "dws_4x4_ancha"),
        cfg=ck_oro["cfg"],
        relu6=False,
        mejor_sd=sd_6,
        mejor_val_train=val_6,
        device_val=args.device_val,
        extra={"linea": "L1_oro62_qat_relu", "origen": args.oro_pth.stem, "n_fake_quant": nfq_6},
    )
    todos_los_modelos.append((etiq_6, res_6))
    logs_experimentos.append({"etiqueta": etiq_6, "historia": hist_6, "validacion": res_6})

    # Evaluar si Línea 1 ya dejó Plata + Bronce/Competencia blindados sobre el umbral
    plata_l1 = [r["acc_int8"] for _, r in todos_los_modelos if "Plata" in r["niveles_en_val"]]
    mejor_plata_l1 = max(plata_l1, default=0.0)
    ejecutar_linea2 = (not args.omitir_linea2) and (
        args.forzar_linea2 or mejor_plata_l1 < args.umbral_linea2
    )
    print(
        f"\nMejor Accuracy INT8 en Plata tras Línea 1: {100 * mejor_plata_l1:.2f}% "
        f"(umbral Línea 2 = {100 * args.umbral_linea2:.2f}%) -> "
        f"{'SE ACTIVA Línea 2' if ejecutar_linea2 else 'Línea 1 suficiente (se omite Línea 2)'}"
    )

    # -----------------------------------------------------------------------
    # LÍNEA 2: Rescate con ReLU6 desde el inicio de hibrida_dws_ir_8x8
    # -----------------------------------------------------------------------
    if ejecutar_linea2:
        print(
            f"\n=== Línea 2: Rescate de hibrida_dws_ir_8x8 con ReLU6 desde cero "
            f"({args.epocas_hibrida} épocas KD suave + QAT) ==="
        )
        etiq_7 = "paso06_hibrida_relu6_kd"
        print(
            f"\n--- [7] {etiq_7}: Desde cero con ReLU6 + KD suave "
            f"({args.epocas_hibrida} ep, lr={args.lr_hibrida}, alpha={args.alpha_kd}, T={args.T_kd}) ---"
        )
        torch.manual_seed(args.seed)
        mod_hib = construir_red(cfg_hibrida, relu6=True)
        sd_7, val_7, hist_7 = entrenar_modelo(
            modelo=mod_hib,
            xtr=xtr,
            ytr=ytr,
            xva=xva_eval,
            yva=yva_eval,
            epocas=args.epocas_hibrida,
            lr=args.lr_hibrida,
            wd=args.wd,
            bs=args.bs,
            teacher=teacher_r56,
            alpha=args.alpha_kd,
            T=args.T_kd,
            prefijo=etiq_7,
        )
        mod_hib_ft, res_7 = guardar_validar_y_registrar(
            etiqueta=etiq_7,
            topologia="hibrida_dws_ir_8x8",
            cfg=cfg_hibrida,
            relu6=True,
            mejor_sd=sd_7,
            mejor_val_train=val_7,
            device_val=args.device_val,
            extra={"linea": "L2_hibrida_relu6_kd"},
        )
        todos_los_modelos.append((etiq_7, res_7))
        logs_experimentos.append({"etiqueta": etiq_7, "historia": hist_7, "validacion": res_7})

        etiq_8 = "paso06_hibrida_relu6_qat"
        print(f"\n--- [8] {etiq_8}: QAT ({args.epocas_qat} ep, lr={args.lr_qat}) sobre {etiq_7} ---")
        torch.manual_seed(args.seed)
        sd_8, val_8, nfq_8, hist_8 = entrenar_qat_pt2e(
            modelo_origen=mod_hib_ft,
            xtr=xtr,
            ytr=ytr,
            xva=xva_eval,
            yva=yva_eval,
            epocas=args.epocas_qat,
            lr=args.lr_qat,
            bs=args.bs,
            teacher=teacher_r56,
            alpha=args.alpha_kd,
            T=args.T_kd,
            prefijo=etiq_8,
        )
        _, res_8 = guardar_validar_y_registrar(
            etiqueta=etiq_8,
            topologia="hibrida_dws_ir_8x8",
            cfg=cfg_hibrida,
            relu6=True,
            mejor_sd=sd_8,
            mejor_val_train=val_8,
            device_val=args.device_val,
            extra={"linea": "L2_hibrida_relu6_qat", "origen": etiq_7, "n_fake_quant": nfq_8},
        )
        todos_los_modelos.append((etiq_8, res_8))
        logs_experimentos.append({"etiqueta": etiq_8, "historia": hist_8, "validacion": res_8})

    # -----------------------------------------------------------------------
    # Resumen consolidado y mejores candidatos por nivel / competencia
    # -----------------------------------------------------------------------
    imprimir_tabla_paso06(todos_los_modelos)

    for niv in ("Bronce", "Plata", "Oro"):
        cands = [(et, r) for et, r in todos_los_modelos if niv in r["niveles_en_val"]]
        if cands:
            et_m, r_m = max(cands, key=lambda x: x[1]["acc_int8"])
            print(
                f"★ Mejor {niv:<6} del Paso 6 (por Acc INT8): {et_m} -> "
                f"INT8={100 * r_m['acc_int8']:.2f}% | .espdl={evaluar.kb(r_m['pesos_bytes'])} | "
                f"RAM={evaluar.kb(r_m['pico_activaciones_bytes'])} | MACs={r_m['macs'] / 1e6:.2f}M | "
                f"Score={r_m['score']:.4f}"
            )

    compiten = [(et, r) for et, r in todos_los_modelos if r["compite_en_val"]]
    if compiten:
        et_c, r_c = min(compiten, key=lambda x: (x[1]["score"], -x[1]["acc_int8"]))
        print(
            f"★ Mejor COMPETENCIA del Paso 6 (menor score con Bronce cumplido): {et_c} -> "
            f"Score={r_c['score']:.4f} | INT8={100 * r_c['acc_int8']:.2f}% | "
            f"Niveles={', '.join(r_c['niveles_en_val'])}"
        )

    ruta_log = SALIDAS_DIR / "paso06_mitigacion_int8.log.json"
    ruta_log.write_text(
        json.dumps(
            {
                "args": {k: str(v) for k, v in vars(args).items()},
                "perfiles_fisicos": perfiles,
                "mejor_plata_linea1": round(mejor_plata_l1, 6),
                "ejecuto_linea2": ejecutar_linea2,
                "experimentos": logs_experimentos,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Log integral del Paso 6 guardado en: {ruta_log.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())