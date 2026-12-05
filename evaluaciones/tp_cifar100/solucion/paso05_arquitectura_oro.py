"""
Paso 5 — Llegada a Oro: Poda Iterativa vs. Entrenamiento desde Cero y Ablación de KD.

Compara 7 modelos dentro de las cotas físicas de Oro (<=64 KB .espdl, <=16 KB RAM, <=2 M MACs)
validando cada uno en INT8 (CPU) sobre val[512:] y registrando todos en historial.json:

  Camino A (poda iterativa desde paso04_iter4_comp_b.pth, 0.72x -> 0.62x -> 0.55x):
    1. paso05_poda_oro62_ce          (50 ep, CE puro)
    2. paso05_poda_oro62_kd_ta       (50 ep, KD suave T=2.0 alpha=0.5 con TA iter2_plata)
    3. paso05_poda_oro62_kd_r56_suave(50 ep, KD suave T=2.0 alpha=0.5 con baseline ResNet-56)
    4. paso05_poda_oro62_kd_r56_fuerte(50 ep, KD fuerte T=4.0 alpha=0.9 -> prueba Capacity Gap)
    5. paso05_poda_oro55_extremo     (50 ep, corte adicional 0.62x -> 0.55x desde el mejor 0.62x)

  Camino B (misma arquitectura 0.62x entrenada desde cero, 200 ep, lr=0.1):
    6. paso05_scratch_oro62_ce       (200 ep, CE puro)
    7. paso05_scratch_oro62_kd_suave (200 ep, KD suave con el mejor profesor hallado en Camino A)

Uso:
    # Verificación física exacta (.espdl, RAM, MACs) sin entrenar (< 10 s en WSL o Colab):
    PYTHONHASHSEED=0 uv run python solucion/paso05_arquitectura_oro.py --solo-estatico

    # Corrida completa en Colab Pro GPU (~45-60 min):
    PYTHONHASHSEED=0 uv run python solucion/paso05_arquitectura_oro.py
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
    HISTORIAL_JSON,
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
from paso04_arquitectura_plata import (  # noqa: E402
    ESPACIO_TOPOLOGIAS,
    escalar_cfg_separable,
    imprimir_tabla_bitacora,
    podar_red_separable,
)

_, ORO_PESOS_MAX, ORO_RAM_MAX, ORO_MACS_MAX, ORO_ACC_MIN = next(
    niv for niv in evaluar.NIVELES if niv[0].lower() == "oro"
)

ESCALON_ORO_62 = (0.62, 12)  # stem <= 12 -> resulta 10 canales, ~59.7 KB .espdl, 13.5 KB RAM, 1.33 M MACs
ESCALON_ORO_55 = (0.55, 10)  # stem <= 10 -> resulta  8 canales, ~51.9 KB .espdl, 12.0 KB RAM, 1.05 M MACs


# ---------------------------------------------------------------------------
# 1. Perfilado físico Oro y registro en historial.json (Regla 6)
# ---------------------------------------------------------------------------

def perfilar_oro(nombre: str, cfg: dict, calib_rapida: list[torch.Tensor]) -> dict:
    """Mide parámetros, capas, RAM, MACs y tamaño real .espdl tras simular estadísticas BN."""
    modelo = modelos.construir(cfg)
    # Un forward en train() puebla running_mean/var para que onnxsim pliegue biases igual que tras entrenar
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

    info = {
        "nombre": nombre,
        "capas_con_peso": capas,
        "parametros": est["parametros"],
        "pesos_bytes": pesos_bytes,
        "pico_activaciones_bytes": est["pico_activaciones_bytes"],
        "pico_en": est["pico_en"],
        "macs": est["macs"],
    }
    info["score_est"] = round(evaluar.score(info), 6)
    info["cumple_fisico_oro"] = (
        pesos_bytes <= ORO_PESOS_MAX
        and est["pico_activaciones_bytes"] <= ORO_RAM_MAX
        and est["macs"] <= ORO_MACS_MAX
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
    """Exporta .pth/.onnx, valida INT8 en val[512:] y guarda el experimento como paso05."""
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
    registrar_historial(etiqueta=etiqueta, paso="paso05_arquitectura_oro", resultado=res_val)
    return modelo_limpio, res_val


def buscar_en_historial(etiqueta: str) -> dict | None:
    """Devuelve la entrada previa de historial.json para una etiqueta, o None."""
    if not HISTORIAL_JSON.exists():
        return None
    historial = json.loads(HISTORIAL_JSON.read_text(encoding="utf-8"))
    for item in historial:
        if item.get("etiqueta") == etiqueta:
            return item
    return None


def cargar_previo_si_existe(
    etiqueta: str,
    cfg_esperada: dict,
    device_val: str,
    forzar: bool = False,
) -> tuple[modelos.Red, dict] | None:
    """Reutiliza .pth/.onnx y validación INT8 desde historial.json si el modelo ya existe."""
    if forzar:
        return None
    ruta_pth = SALIDAS_DIR / f"{etiqueta}.pth"
    ruta_onnx = SALIDAS_DIR / f"{etiqueta}.onnx"
    if not (ruta_pth.exists() and ruta_onnx.exists()):
        return None

    ck = torch.load(ruta_pth, map_location="cpu")
    modelo_limpio = modelos.construir(ck.get("cfg", cfg_esperada))
    modelo_limpio.load_state_dict(ck["state_dict"])

    prev = buscar_en_historial(etiqueta)
    if prev is not None:
        print(
            f"\n[caché] Reutilizando [{etiqueta}] desde {ruta_pth.name} e historial.json "
            f"(float={100 * prev['acc_float']:.2f}% | INT8={100 * prev['acc_int8']:.2f}%)"
        )
        return modelo_limpio, prev

    print(f"\n[caché] Encontrado {ruta_pth.name} sin entrada en historial.json; validando INT8...")
    res_val = validar_int8_en_val(ruta_onnx, device=device_val)
    registrar_historial(etiqueta=etiqueta, paso="paso05_arquitectura_oro", resultado=res_val)
    return modelo_limpio, res_val

# ---------------------------------------------------------------------------
# 2. Flujo principal del Paso 5
# ---------------------------------------------------------------------------

def main() -> int:
    evaluar.fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--solo-estatico",
        action="store_true",
        help="Verifica desglose y cotas físicas exactas (.espdl/RAM/MACs) de 0.62x y 0.55x sin entrenar.",
    )
    ap.add_argument(
        "--origen-pth",
        type=Path,
        default=SALIDAS_DIR / "paso04_iter4_comp_b.pth",
        help="Checkpoint puente del Paso 4 desde donde continúa la poda iterativa.",
    )
    ap.add_argument(
        "--ta-pth",
        type=Path,
        default=SALIDAS_DIR / "paso04_iter2_plata_kd_r56.pth",
        help="Teacher Assistant cercano (modelo ganador de Plata en Paso 4).",
    )
    ap.add_argument("--epocas-ft", type=int, default=50, help="Épocas de fine-tuning tras podar a Oro.")
    ap.add_argument("--epocas-scratch", type=int, default=200, help="Épocas para entrenar Oro desde cero.")
    ap.add_argument("--lr-ft", type=float, default=0.03)
    ap.add_argument("--lr-scratch", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--calib-imgs", type=int, default=640)
    ap.add_argument("--alpha-suave", type=float, default=0.5)
    ap.add_argument("--T-suave", type=float, default=2.0)
    ap.add_argument("--alpha-fuerte", type=float, default=0.9)
    ap.add_argument("--T-fuerte", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device-val", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument(
        "--forzar",
        action="store_true",
        help="Reentrena y revalida todos los modelos aunque ya existan en salidas/ y historial.json.",
    )
    args = ap.parse_args()

    # Determinar topología base (si origen-pth existe se toma de allí; sino se usa dws_4x4_ancha)
    topologia_nombre = "dws_4x4_ancha"
    ck_origen = None
    if args.origen_pth.exists():
        ck_origen = torch.load(args.origen_pth, map_location="cpu")
        topologia_nombre = ck_origen.get("topologia", topologia_nombre)

    cfg_base = ESPACIO_TOPOLOGIAS[topologia_nombre]["cfg"]
    cfg_oro62 = escalar_cfg_separable(cfg_base, *ESCALON_ORO_62)
    cfg_oro55 = escalar_cfg_separable(cfg_base, *ESCALON_ORO_55)

    torch.manual_seed(args.seed)
    calib_rapida = [torch.randn(32, 3, 32, 32), torch.randn(32, 3, 32, 32)]
    perfiles = [
        perfilar_oro("oro_0.62x", cfg_oro62, calib_rapida),
        perfilar_oro("oro_0.55x", cfg_oro55, calib_rapida),
    ]

    print(
        f"\n=== Chequeo físico de candidatos Oro (<= {evaluar.kb(ORO_PESOS_MAX)} .espdl | "
        f"<= {evaluar.kb(ORO_RAM_MAX)} RAM | <= {ORO_MACS_MAX / 1e6:.1f} M MACs) ==="
    )
    print(f"{'Arquitectura':<16} | {'Capas':>5} | {'Paráms':>7} | {'.espdl':>18} | {'RAM':>8} | {'MACs':>7} | {'Score':>7} | {'Oro'}")
    print("-" * 92)
    for p in perfiles:
        espdl_s = f"{evaluar.kb(p['pesos_bytes'])} ({p['pesos_bytes']:,}B)"
        ok_s = "OK" if p["cumple_fisico_oro"] else "EXCEDE"
        print(
            f"{p['nombre']:<16} | {p['capas_con_peso']:>5d} | {p['parametros']:>7,d} | "
            f"{espdl_s:>18} | {evaluar.kb(p['pico_activaciones_bytes']):>8} | "
            f"{p['macs'] / 1e6:>5.2f} M | {p['score_est']:>7.4f} | {ok_s}"
        )

    if any(not p["cumple_fisico_oro"] for p in perfiles):
        raise RuntimeError("Alguno de los candidatos proyectados excede las cotas físicas de Oro.")

    imprimir_desglose("oro_0.62x", desglosar_por_etapa(modelos.construir(cfg_oro62)))

    if args.solo_estatico:
        return 0

    if ck_origen is None:
        raise FileNotFoundError(f"No se encontró el checkpoint puente requerido: {args.origen_pth}")
    if not args.ta_pth.exists():
        raise FileNotFoundError(f"No se encontró el Teacher Assistant requerido: {args.ta_pth}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDispositivo de entrenamiento: {dev}")

    d = datos.cargar_splits()
    xtr = datos.normalizar(d["train"][0].to(dev))
    ytr = d["train"][1].to(dev)
    xva_eval = datos.normalizar(d["val"][0][evaluar.N_CALIB:].to(dev))
    yva_eval = d["val"][1][evaluar.N_CALIB:].to(dev)
    x_calib_poda = xtr[:args.calib_imgs]

    # Cargar puente 0.72x y profesores (Teacher Assistant + baseline ResNet-56)
    cfg_origen = ck_origen["cfg"]
    mod_origen = modelos.construir(cfg_origen).to(dev)
    mod_origen.load_state_dict(ck_origen["state_dict"])
    acc_origen = evaluar_torch(mod_origen, xva_eval, yva_eval)

    ck_ta = torch.load(args.ta_pth, map_location=dev)
    teacher_ta = modelos.construir(ck_ta["cfg"]).to(dev)
    teacher_ta.load_state_dict(ck_ta["state_dict"])
    teacher_ta.eval()
    acc_ta = evaluar_torch(teacher_ta, xva_eval, yva_eval)

    ck_r56 = torch.load(TP_DIR / "baseline_resnet56.pth", map_location=dev)
    teacher_r56 = modelos.construir(ck_r56["cfg"]).to(dev)
    teacher_r56.load_state_dict(ck_r56["state_dict"])
    teacher_r56.eval()
    acc_r56 = evaluar_torch(teacher_r56, xva_eval, yva_eval)

    print(
        f"Puente 0.72x ({args.origen_pth.name}): val[512:] float = {100 * acc_origen:.2f}%\n"
        f"Teacher Assistant ({args.ta_pth.name}): val[512:] float = {100 * acc_ta:.2f}%\n"
        f"Profesor original (baseline_resnet56.pth): val[512:] float = {100 * acc_r56:.2f}%"
    )

    todos_los_modelos: list[tuple[str, dict]] = []
    logs_experimentos: list[dict] = []

    # -----------------------------------------------------------------------
    # CAMINO A: Poda iterativa 0.72x -> 0.62x + ablación CE vs KD en Oro
    # -----------------------------------------------------------------------
    variantes_poda_62 = [
        ("paso05_poda_oro62_ce", "CE puro (sin KD)", None, 0.0, 1.0),
        ("paso05_poda_oro62_kd_ta", "KD suave con Teacher Assistant (iter2_plata)", teacher_ta, args.alpha_suave, args.T_suave),
        ("paso05_poda_oro62_kd_r56_suave", "KD suave con baseline ResNet-56", teacher_r56, args.alpha_suave, args.T_suave),
        ("paso05_poda_oro62_kd_r56_fuerte", "KD fuerte con baseline ResNet-56 (Capacity Gap)", teacher_r56, args.alpha_fuerte, args.T_fuerte),
    ]

    sd_oro62_recien_podado: dict[str, torch.Tensor] | None = None
    acc_post_poda_62: float | None = None

    modelos_62: dict[str, tuple[modelos.Red, dict]] = {}
    for etiq, desc, prof, alpha, temp in variantes_poda_62:
        prev = cargar_previo_si_existe(etiq, cfg_oro62, args.device_val, forzar=args.forzar)
        if prev is not None:
            mod_limpio, res_val = prev
            modelos_62[etiq] = (mod_limpio, res_val)
            todos_los_modelos.append((etiq, res_val))
            logs_experimentos.append({"etiqueta": etiq, "descripcion": desc, "desde_cache": True, "validacion": res_val})
            continue

        if sd_oro62_recien_podado is None:
            mod_oro62_podado, canales_oro62 = podar_red_separable(
                modelo_origen=mod_origen,
                cfg_origen=cfg_origen,
                cfg_destino=cfg_oro62,
                x_calib=x_calib_poda,
                bs=args.bs,
            )
            acc_post_poda_62 = evaluar_torch(mod_oro62_podado.to(dev), xva_eval, yva_eval)
            sd_oro62_recien_podado = {k: v.detach().cpu().clone() for k, v in mod_oro62_podado.cpu().state_dict().items()}
            print(
                f"\n=== Camino A: Poda 0.72x -> 0.62x (canales={canales_oro62}) | "
                f"val[512:] recién podado (sin FT): {100 * acc_post_poda_62:.2f}% ==="
            )

        print(f"\n--- [{etiq}] {desc} ({args.epocas_ft} épocas, lr={args.lr_ft}, alpha={alpha}, T={temp}) ---")
        mod_init = modelos.construir(cfg_oro62)
        mod_init.load_state_dict(sd_oro62_recien_podado)

        torch.manual_seed(args.seed)
        sd_ft, val_ft, hist_ft = entrenar_modelo(
            modelo=mod_init,
            xtr=xtr,
            ytr=ytr,
            xva=xva_eval,
            yva=yva_eval,
            epocas=args.epocas_ft,
            lr=args.lr_ft,
            wd=args.wd,
            bs=args.bs,
            teacher=prof,
            alpha=alpha,
            T=temp,
            prefijo=etiq,
        )
        mod_limpio, res_val = guardar_validar_y_registrar(
            etiqueta=etiq,
            topologia=topologia_nombre,
            cfg=cfg_oro62,
            mejor_sd=sd_ft,
            mejor_val_float=val_ft,
            device_val=args.device_val,
            extra={
                "camino": "A_poda_oro62",
                "factor_escala": ESCALON_ORO_62[0],
                "acc_post_poda_sin_ft": round(acc_post_poda_62, 6),
                "kd_alpha": alpha,
                "kd_T": temp,
            },
        )
        modelos_62[etiq] = (mod_limpio, res_val)
        todos_los_modelos.append((etiq, res_val))
        logs_experimentos.append({"etiqueta": etiq, "descripcion": desc, "historia": hist_ft, "validacion": res_val})

    # Elegir el mejor 0.62x de Camino A en INT8 para continuar a 0.55x
    mejor_etiq_62 = max(modelos_62.keys(), key=lambda k: modelos_62[k][1]["acc_int8"])
    mod_mejor_62, res_mejor_62 = modelos_62[mejor_etiq_62]
    print(
        f"\n★ Mejor 0.62x del Camino A: {mejor_etiq_62} "
        f"(Acc INT8 = {100 * res_mejor_62['acc_int8']:.2f}%, float = {100 * res_mejor_62['acc_float']:.2f}%)"
    )

    # Elegir el mejor profesor suave entre TA y ResNet-56 (y decidir si en 0.55x/scratch usamos KD suave o CE)
    mejor_kd_suave_etiq = max(
        ["paso05_poda_oro62_kd_ta", "paso05_poda_oro62_kd_r56_suave"],
        key=lambda k: modelos_62[k][1]["acc_int8"],
    )
    prof_suave_ganador = teacher_ta if mejor_kd_suave_etiq == "paso05_poda_oro62_kd_ta" else teacher_r56
    nombre_prof_suave = "Teacher Assistant (iter2_plata)" if prof_suave_ganador is teacher_ta else "baseline_resnet56.pth"

    usar_kd_en_55 = modelos_62[mejor_kd_suave_etiq][1]["acc_int8"] >= modelos_62["paso05_poda_oro62_ce"][1]["acc_int8"]
    prof_55 = prof_suave_ganador if usar_kd_en_55 else None
    alpha_55 = args.alpha_suave if usar_kd_en_55 else 0.0
    temp_55 = args.T_suave if usar_kd_en_55 else 1.0

    # Escalón extremo 0.62x -> 0.55x
    etiq_55 = "paso05_poda_oro55_extremo"
    prev_55 = cargar_previo_si_existe(etiq_55, cfg_oro55, args.device_val, forzar=args.forzar)
    if prev_55 is not None:
        _, res_55 = prev_55
        todos_los_modelos.append((etiq_55, res_55))
        logs_experimentos.append({"etiqueta": etiq_55, "desde_cache": True, "validacion": res_55})
    else:
        mod_oro55_podado, canales_oro55 = podar_red_separable(
            modelo_origen=mod_mejor_62.to(dev),
            cfg_origen=cfg_oro62,
            cfg_destino=cfg_oro55,
            x_calib=x_calib_poda,
            bs=args.bs,
        )
        acc_post_poda_55 = evaluar_torch(mod_oro55_podado.to(dev), xva_eval, yva_eval)
        print(
            f"\n--- [{etiq_55}] Poda 0.62x -> 0.55x (canales={canales_oro55}) | "
            f"recién podado: {100 * acc_post_poda_55:.2f}% | alpha={alpha_55}, T={temp_55} ---"
        )
        torch.manual_seed(args.seed)
        sd_55, val_55, hist_55 = entrenar_modelo(
            modelo=mod_oro55_podado,
            xtr=xtr,
            ytr=ytr,
            xva=xva_eval,
            yva=yva_eval,
            epocas=args.epocas_ft,
            lr=args.lr_ft,
            wd=args.wd,
            bs=args.bs,
            teacher=prof_55,
            alpha=alpha_55,
            T=temp_55,
            prefijo=etiq_55,
        )
        _, res_55 = guardar_validar_y_registrar(
            etiqueta=etiq_55,
            topologia=topologia_nombre,
            cfg=cfg_oro55,
            mejor_sd=sd_55,
            mejor_val_float=val_55,
            device_val=args.device_val,
            extra={
                "camino": "A_poda_oro55_extremo",
                "factor_escala": ESCALON_ORO_55[0],
                "acc_post_poda_sin_ft": round(acc_post_poda_55, 6),
                "kd_alpha": alpha_55,
                "kd_T": temp_55,
                "origen": mejor_etiq_62,
            },
        )
        todos_los_modelos.append((etiq_55, res_55))
        logs_experimentos.append({"etiqueta": etiq_55, "historia": hist_55, "validacion": res_55})

    # -----------------------------------------------------------------------
    # CAMINO B: Entrenamiento desde cero de oro_0.62x (200 épocas, lr=0.1)
    # -----------------------------------------------------------------------
    print(
        f"\n=== Camino B: Entrenamiento desde cero de oro_0.62x "
        f"({args.epocas_scratch} épocas, lr={args.lr_scratch}) ==="
    )
    for etiq_sc, desc_sc, prof_sc, alpha_sc, temp_sc in [
        ("paso05_scratch_oro62_ce", "Desde cero con CE puro", None, 0.0, 1.0),
        (
            "paso05_scratch_oro62_kd_suave",
            f"Desde cero con KD suave ({nombre_prof_suave}, T={args.T_suave}, alpha={args.alpha_suave})",
            prof_suave_ganador,
            args.alpha_suave,
            args.T_suave,
        ),
    ]:
        prev_sc = cargar_previo_si_existe(etiq_sc, cfg_oro62, args.device_val, forzar=args.forzar)
        if prev_sc is not None:
            _, res_sc = prev_sc
            todos_los_modelos.append((etiq_sc, res_sc))
            logs_experimentos.append({"etiqueta": etiq_sc, "descripcion": desc_sc, "desde_cache": True, "validacion": res_sc})
            continue

        print(f"\n--- [{etiq_sc}] {desc_sc} ---")
        torch.manual_seed(args.seed)
        mod_sc = modelos.construir(cfg_oro62)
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
            teacher=prof_sc,
            alpha=alpha_sc,
            T=temp_sc,
            prefijo=etiq_sc,
        )
        _, res_sc = guardar_validar_y_registrar(
            etiqueta=etiq_sc,
            topologia=topologia_nombre,
            cfg=cfg_oro62,
            mejor_sd=sd_sc,
            mejor_val_float=val_sc,
            device_val=args.device_val,
            extra={
                "camino": "B_scratch_oro62",
                "factor_escala": ESCALON_ORO_62[0],
                "kd_alpha": alpha_sc,
                "kd_T": temp_sc,
            },
        )
        todos_los_modelos.append((etiq_sc, res_sc))
        logs_experimentos.append({"etiqueta": etiq_sc, "descripcion": desc_sc, "historia": hist_sc, "validacion": res_sc})

    # -----------------------------------------------------------------------
    # Resumen consolidado y selección del campeón de Oro en val[512:]
    # -----------------------------------------------------------------------
    imprimir_tabla_bitacora(todos_los_modelos)

    cumplen_oro = [(et, r) for et, r in todos_los_modelos if "Oro" in r["niveles_en_val"]]
    if cumplen_oro:
        ganador_oro, res_ganador = max(cumplen_oro, key=lambda x: x[1]["acc_int8"])
        print(
            f"\n★ GANADOR DE ORO EN val[512:]: {ganador_oro} -> "
            f"INT8 = {100 * res_ganador['acc_int8']:.2f}% | Float = {100 * res_ganador['acc_float']:.2f}% | "
            f"Caída = {res_ganador['caida_int8_pts']:+.2f} pts | "
            f".espdl = {evaluar.kb(res_ganador['pesos_bytes'])} | "
            f"RAM = {evaluar.kb(res_ganador['pico_activaciones_bytes'])} | "
            f"MACs = {res_ganador['macs'] / 1e6:.2f} M | Score = {res_ganador['score']:.4f}"
        )
    else:
        print("\n[AVISO] Ningún modelo alcanzó Oro completo en val[512:]; revisar tabla y Paso 6.")

    ruta_log = SALIDAS_DIR / "paso05_arquitectura_oro.log.json"
    ruta_log.write_text(
        json.dumps(
            {
                "args": {k: str(v) for k, v in vars(args).items()},
                "topologia": topologia_nombre,
                "perfiles_fisicos_oro": perfiles,
                "cfg_oro62": cfg_oro62,
                "cfg_oro55": cfg_oro55,
                "mejor_62_camino_a": mejor_etiq_62,
                "experimentos": logs_experimentos,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Log integral del Paso 5 guardado en: {ruta_log.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())