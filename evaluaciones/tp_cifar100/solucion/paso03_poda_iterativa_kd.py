"""
Paso 3 — Poda Estructurada Iterativa + Knowledge Distillation (KD).

Escala suavemente desde baseline_resnet56.pth guiado por KD de Hinton:
  1. Escalón intermedio: (16, 32, 64)x9 -> (13, 28, 50)x5 + FT corto con KD
  2. Escalón Bronce:     (13, 28, 50)x5 -> (10, 22, 40)x3 + FT con KD (misma red del Paso 2)
  3. Escalón Plata:      (10, 22, 40)x3 -> ( 8, 16, 32)x2 + FT con KD (techo físico ResNet en Plata)

Uso (en Colab GPU, ~18-20 min total):
    PYTHONHASHSEED=0 uv run python solucion/paso03_poda_iterativa_kd.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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


def ejecutar_escalon(
    nombre: str,
    modelo_origen: modelos.Red,
    cfg_origen: dict,
    anchos_destino: tuple[int, int, int],
    bloques_destino: int,
    x_calib: torch.Tensor,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xva: torch.Tensor,
    yva: torch.Tensor,
    teacher: modelos.Red,
    epocas: int,
    lr: float,
    wd: float,
    bs: int,
    alpha: float,
    T: float,
    exportar_y_validar: bool,
    device_val: str,
) -> tuple[modelos.Red, dict, dict]:
    """Ejecuta un escalón de poda estructurada + recuperación con KD."""
    dev = xtr.device
    podado, cfg_podado, detalle = podar_resnet_estructurado(
        modelo_origen=modelo_origen,
        cfg_origen=cfg_origen,
        anchos_destino=anchos_destino,
        bloques_destino=bloques_destino,
        x_calib=x_calib,
    )

    est = medir_estatico(podado)
    acc_post_poda = evaluar_torch(podado.to(dev), xva, yva)
    print(
        f"\n=== [{nombre}] Poda -> anchos={anchos_destino}, bloques={bloques_destino} ==="
    )
    print(f"Bloques conservados: {detalle['bloques_elegidos']}")
    print(
        f"Estático -> Parámetros: {est['parametros']:,} | "
        f"MACs: {est['macs'] / 1e6:.2f} M | "
        f"Pico RAM: {evaluar.kb(est['pico_activaciones_bytes'])}"
    )
    print(f"Accuracy float en val[512:] recién podado (sin FT): {100 * acc_post_poda:.2f}%")
    print(
        f"Recuperando con KD ({epocas} épocas, lr={lr}, alpha={alpha}, T={T})...",
        flush=True,
    )

    mejor_sd, mejor_val, historia = entrenar_modelo(
        modelo=podado,
        xtr=xtr,
        ytr=ytr,
        xva=xva,
        yva=yva,
        epocas=epocas,
        lr=lr,
        wd=wd,
        bs=bs,
        teacher=teacher,
        alpha=alpha,
        T=T,
        prefijo=nombre,
    )

    SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
    modelo_recuperado = modelos.construir(cfg_podado)
    modelo_recuperado.load_state_dict(mejor_sd)

    ruta_pth = SALIDAS_DIR / f"{nombre}.pth"
    torch.save({"cfg": cfg_podado, "state_dict": modelo_recuperado.state_dict()}, ruta_pth)

    registro = {
        "nombre": nombre,
        "cfg": cfg_podado,
        "detalle_poda": detalle,
        "epocas": epocas,
        "lr": lr,
        "alpha": alpha,
        "T": T,
        "acc_post_poda_sin_ft": round(acc_post_poda, 6),
        "mejor_val_float_ft": round(mejor_val, 6),
        "historia": historia,
    }

    if exportar_y_validar:
        ruta_onnx = SALIDAS_DIR / f"{nombre}.onnx"
        modelos.exportar_onnx(modelo_recuperado, ruta_onnx)
        res_val = validar_int8_en_val(ruta_onnx, device=device_val)
        res_val["acc_post_poda_sin_ft"] = round(acc_post_poda, 6)
        res_val["mejor_val_float_ft"] = round(mejor_val, 6)
        res_val["kd_alpha"] = alpha
        res_val["kd_T"] = T
        imprimir_resumen_val(res_val)
        registrar_historial(etiqueta=nombre, paso="paso03_poda_iterativa_kd", resultado=res_val)
        registro["validacion_int8"] = res_val

    return modelo_recuperado, cfg_podado, registro


def main() -> int:
    evaluar.fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib-imgs", type=int, default=640)
    ap.add_argument("--epocas-inter", type=int, default=35, help="Épocas del escalón intermedio (13,28,50)x5.")
    ap.add_argument("--epocas-bronce", type=int, default=80, help="Épocas del escalón Bronce (10,22,40)x3.")
    ap.add_argument("--epocas-plata", type=int, default=80, help="Épocas del escalón Plata (8,16,32)x2.")
    ap.add_argument("--lr-inter", type=float, default=0.02)
    ap.add_argument("--lr-final", type=float, default=0.03)
    ap.add_argument("--alpha-bronce", type=float, default=0.7, help="Peso KD para escalón intermedio y Bronce.")
    ap.add_argument("--alpha-plata", type=float, default=0.5, help="Peso KD moderado para escalón Plata.")
    ap.add_argument("--T", type=float, default=4.0, help="Temperatura de destilación.")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device-val", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo de entrenamiento: {dev}")

    d = datos.cargar_splits()
    xtr = datos.normalizar(d["train"][0].to(dev))
    ytr = d["train"][1].to(dev)
    xva_eval = datos.normalizar(d["val"][0][evaluar.N_CALIB:].to(dev))
    yva_eval = d["val"][1][evaluar.N_CALIB:].to(dev)
    x_calib = xtr[:args.calib_imgs]

    # Profesor fijo: baseline_resnet56.pth
    ck_base = torch.load(TP_DIR / "baseline_resnet56.pth", map_location=dev)
    teacher = modelos.construir(ck_base["cfg"]).to(dev)
    teacher.load_state_dict(ck_base["state_dict"])
    teacher.eval()
    acc_teacher = evaluar_torch(teacher, xva_eval, yva_eval)
    print(f"Profesor cargado: baseline_resnet56.pth (val[512:] float = {100 * acc_teacher:.2f}%)")

    # copia limpia en CPU como punto de partida de la cadena de poda
    modelo_base_origen = modelos.construir(ck_base["cfg"])
    modelo_base_origen.load_state_dict(ck_base["state_dict"])

    # 1. Escalón intermedio suave: (16, 32, 64)x9 -> (13, 28, 50)x5
    mod_inter, cfg_inter, reg_inter = ejecutar_escalon(
        nombre="paso03_intermedio",
        modelo_origen=modelo_base_origen.to(dev),
        cfg_origen=ck_base["cfg"],
        anchos_destino=(13, 28, 50),
        bloques_destino=5,
        x_calib=x_calib,
        xtr=xtr,
        ytr=ytr,
        xva=xva_eval,
        yva=yva_eval,
        teacher=teacher,
        epocas=args.epocas_inter,
        lr=args.lr_inter,
        wd=args.wd,
        bs=args.bs,
        alpha=args.alpha_bronce,
        T=args.T,
        exportar_y_validar=False,
        device_val=args.device_val,
    )

    # 2. Escalón Bronce: (13, 28, 50)x5 -> (10, 22, 40)x3 (misma arquitectura exacta del Paso 2)
    mod_bronce, cfg_bronce, reg_bronce = ejecutar_escalon(
        nombre="paso03_resnet_bronce",
        modelo_origen=mod_inter.to(dev),
        cfg_origen=cfg_inter,
        anchos_destino=(10, 22, 40),
        bloques_destino=3,
        x_calib=x_calib,
        xtr=xtr,
        ytr=ytr,
        xva=xva_eval,
        yva=yva_eval,
        teacher=teacher,
        epocas=args.epocas_bronce,
        lr=args.lr_final,
        wd=args.wd,
        bs=args.bs,
        alpha=args.alpha_bronce,
        T=args.T,
        exportar_y_validar=True,
        device_val=args.device_val,
    )

    # 3. Escalón Plata: (10, 22, 40)x3 -> (8, 16, 32)x2 (cotas físicas de Plata: 24 KB RAM, 6.78 M MACs)
    _, _, reg_plata = ejecutar_escalon(
        nombre="paso03_resnet_plata",
        modelo_origen=mod_bronce.to(dev),
        cfg_origen=cfg_bronce,
        anchos_destino=(8, 16, 32),
        bloques_destino=2,
        x_calib=x_calib,
        xtr=xtr,
        ytr=ytr,
        xva=xva_eval,
        yva=yva_eval,
        teacher=teacher,
        epocas=args.epocas_plata,
        lr=args.lr_final,
        wd=args.wd,
        bs=args.bs,
        alpha=args.alpha_plata,
        T=args.T,
        exportar_y_validar=True,
        device_val=args.device_val,
    )

    ruta_log = SALIDAS_DIR / "paso03_iterativa_kd.log.json"
    ruta_log.write_text(
        json.dumps(
            {
                "args": {k: str(v) for k, v in vars(args).items()},
                "acc_teacher_val": round(acc_teacher, 6),
                "escalones": [reg_inter, reg_bronce, reg_plata],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nCadena completa finalizada. Log guardado en: {ruta_log.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
