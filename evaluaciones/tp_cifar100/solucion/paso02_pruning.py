"""
Paso 2 — Poda Estructurada Directa del Baseline + Fine-Tuning Simple (sin KD).

Recorta ResNet-56 ((16, 32, 64) x 9 bloques) de un solo golpe a una ResNet
compacta ((10, 22, 40) x 3 bloques -> 30.0 KB RAM, 17.12 M MACs, ~151.5 KB .espdl)
usando importancia por activaciones medias (ejemplos/pruning/script03.py) y
reentrena en GPU guardando la mejor época sobre val[512:].

Uso (en Colab GPU):
    PYTHONHASHSEED=0 uv run python solucion/paso02_poda_directa.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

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


# ---------------------------------------------------------------------------
# 1. Importancia por activaciones y poda estructurada de ResNet
# ---------------------------------------------------------------------------

def medir_importancia_resnet(
    modelo: modelos.Red,
    x_calib: torch.Tensor,
    bs: int = 128,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, float]]:
    """
    Mide la activación media absoluta E[|A|] pasando `x_calib` por `modelo`:
      - imp_out[idx]: importancia por canal a la salida de features[idx]
      - imp_mid[idx]: importancia por canal a la salida de features[idx].c1 (interno al bloque)
      - imp_blk[idx]: importancia escalar de la rama residual features[idx].c2
    """
    modelo.eval()
    acum_out: dict[int, list[torch.Tensor]] = {}
    acum_mid: dict[int, list[torch.Tensor]] = {}
    acum_blk: dict[int, list[torch.Tensor]] = {}
    hooks = []

    for idx, mod in enumerate(modelo.features):
        hooks.append(
            mod.register_forward_hook(
                lambda m, inp, out, k=idx: acum_out.setdefault(k, []).append(
                    out.detach().float().abs().mean(dim=(0, 2, 3)).cpu()
                )
            )
        )
        if idx >= 1:
            hooks.append(
                mod.c1.register_forward_hook(
                    lambda m, inp, out, k=idx: acum_mid.setdefault(k, []).append(
                        out.detach().float().abs().mean(dim=(0, 2, 3)).cpu()
                    )
                )
            )
            hooks.append(
                mod.c2.register_forward_hook(
                    lambda m, inp, out, k=idx: acum_blk.setdefault(k, []).append(
                        out.detach().float().abs().mean().cpu()
                    )
                )
            )

    dev = next(modelo.parameters()).device
    with torch.no_grad():
        for i in range(0, len(x_calib), bs):
            modelo(x_calib[i:i + bs].to(dev))

    for h in hooks:
        h.remove()

    imp_out = {k: torch.stack(v).mean(0) for k, v in acum_out.items()}
    imp_mid = {k: torch.stack(v).mean(0) for k, v in acum_mid.items()}
    imp_blk = {k: torch.stack(v).mean().item() for k, v in acum_blk.items()}
    return imp_out, imp_mid, imp_blk


def _copiar_conv_bn(
    dst_seq: nn.Sequential,
    src_seq: nn.Sequential,
    idx_in: torch.Tensor,
    idx_out: torch.Tensor,
) -> None:
    """Copia filtros seleccionados de Conv2d + parámetros y estadísticas de BatchNorm2d."""
    dst_conv, dst_bn = dst_seq[0], dst_seq[1]
    src_conv, src_bn = src_seq[0], src_seq[1]

    dst_conv.weight.copy_(src_conv.weight[idx_out][:, idx_in])
    dst_bn.weight.copy_(src_bn.weight[idx_out])
    dst_bn.bias.copy_(src_bn.bias[idx_out])
    dst_bn.running_mean.copy_(src_bn.running_mean[idx_out])
    dst_bn.running_var.copy_(src_bn.running_var[idx_out])
    dst_bn.num_batches_tracked.copy_(src_bn.num_batches_tracked)


def podar_resnet_estructurado(
    modelo_origen: modelos.Red,
    cfg_origen: dict,
    anchos_destino: tuple[int, int, int],
    bloques_destino: int,
    x_calib: torch.Tensor,
) -> tuple[modelos.Red, dict, dict]:
    """
    Construye una ResNet físicamente más angosta y corta copiando los bloques
    y canales de mayor activación media desde `modelo_origen`.
    """
    imp_out, imp_mid, imp_blk = medir_importancia_resnet(modelo_origen, x_calib)
    modelo_cpu = modelo_origen.eval().cpu()

    rangos_etapa: list[list[int]] = []
    cursor = 1
    for _, _, n_orig, _, _ in cfg_origen["stages"]:
        rangos_etapa.append(list(range(cursor, cursor + n_orig)))
        cursor += n_orig

    keeps_etapa: list[torch.Tensor] = []
    bloques_elegidos: list[list[int]] = []

    for s_idx, indices in enumerate(rangos_etapa):
        # Los bloques de una misma etapa comparten el carril residual de canales
        fuentes = ([0] if s_idx == 0 else []) + indices
        imp_canal = torch.stack([imp_out[k] for k in fuentes]).mean(0)
        keep_c = imp_canal.topk(anchos_destino[s_idx]).indices.sort().values
        keeps_etapa.append(keep_c)

        # Si el primer bloque hace downsampling (atajo != None), es obligatorio conservarlo
        primero = indices[0]
        if modelo_cpu.features[primero].atajo is not None:
            resto = sorted(indices[1:], key=lambda k: imp_blk[k], reverse=True)[:bloques_destino - 1]
            elegidos = sorted([primero] + resto)
        else:
            elegidos = sorted(sorted(indices, key=lambda k: imp_blk[k], reverse=True)[:bloques_destino])
        bloques_elegidos.append(elegidos)

    cfg_destino = modelos.resnet_cifar(bloques_destino, anchos=anchos_destino)
    podado = modelos.construir(cfg_destino).eval()

    with torch.no_grad():
        _copiar_conv_bn(podado.features[0], modelo_cpu.features[0], torch.arange(3), keeps_etapa[0])

        dst_idx = 1
        for s_idx, elegidos in enumerate(bloques_elegidos):
            keep_out = keeps_etapa[s_idx]
            for pos, src_idx in enumerate(elegidos):
                keep_in = keeps_etapa[s_idx - 1] if (s_idx > 0 and pos == 0) else keep_out
                src_blk = modelo_cpu.features[src_idx]
                dst_blk = podado.features[dst_idx]

                keep_m = imp_mid[src_idx].topk(len(keep_out)).indices.sort().values
                _copiar_conv_bn(dst_blk.c1, src_blk.c1, keep_in, keep_m)
                _copiar_conv_bn(dst_blk.c2, src_blk.c2, keep_m, keep_out)
                if dst_blk.atajo is not None:
                    _copiar_conv_bn(dst_blk.atajo, src_blk.atajo, keep_in, keep_out)
                dst_idx += 1

        podado.fc.weight.copy_(modelo_cpu.fc.weight[:, keeps_etapa[-1]])
        podado.fc.bias.copy_(modelo_cpu.fc.bias)

    detalle_poda = {
        "bloques_elegidos": bloques_elegidos,
        "canales_elegidos": [k.tolist() for k in keeps_etapa],
    }
    return podado, cfg_destino, detalle_poda


# ---------------------------------------------------------------------------
# 2. Evaluación rápida en GPU y lazo de entrenamiento / fine-tuning
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluar_torch(modelo: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 1000) -> float:
    modelo.eval()
    ok = 0
    for xb, yb in datos.batches(x, y, bs, shuffle=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=xb.is_cuda):
            ok += (modelo(xb).argmax(1) == yb).sum().item()
    return ok / len(x)


def entrenar_modelo(
    modelo: nn.Module,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xva: torch.Tensor,
    yva: torch.Tensor,
    epocas: int,
    lr: float = 0.02,
    wd: float = 5e-4,
    bs: int = 128,
    teacher: nn.Module | None = None,
    alpha: float = 0.0,
    T: float = 4.0,
    prefijo: str = "ft",
) -> tuple[dict[str, torch.Tensor], float, list[dict]]:
    """
    Misma receta base de entrenar.py (SGD + Nesterov + OneCycleLR + crop/flip + AMP),
    pero guardando siempre el state_dict de la MEJOR época medida sobre val[512:].
    """
    dev = xtr.device
    modelo = modelo.to(dev).to(memory_format=torch.channels_last)
    if teacher is not None:
        teacher = teacher.to(dev).to(memory_format=torch.channels_last).eval()

    opt = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    pasos_totales = epocas * ((len(xtr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=lr,
        total_steps=pasos_totales,
        pct_start=0.05,
        anneal_strategy="cos",
        div_factor=10,
        final_div_factor=1000,
    )
    scaler = torch.amp.GradScaler(enabled=(dev.type == "cuda"))

    historia: list[dict] = []
    mejor_val = -1.0
    mejor_epoca = 0
    mejor_sd: dict[str, torch.Tensor] = {}
    t0 = time.time()

    for ep in range(1, epocas + 1):
        modelo.train()
        for xb, yb in datos.batches(xtr, ytr, bs, shuffle=True):
            xb = datos.augment(xb).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                s = modelo(xb)
                loss = F.cross_entropy(s, yb)
                if teacher is not None and alpha > 0.0:
                    with torch.no_grad():
                        t = teacher(xb)
                    kd = F.kl_div(
                        F.log_softmax(s.float() / T, dim=1),
                        F.softmax(t.float() / T, dim=1),
                        reduction="batchmean",
                    ) * (T ** 2)
                    loss = alpha * kd + (1.0 - alpha) * loss

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        acc_val = evaluar_torch(modelo, xva, yva)
        if acc_val > mejor_val:
            mejor_val = acc_val
            mejor_epoca = ep
            mejor_sd = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epocas:
            historia.append({"epoca": ep, "val_512_rest": round(acc_val, 6), "seg": round(time.time() - t0, 1)})
            print(
                f"[{prefijo}] ep {ep:3d}/{epocas} | val[512:] {100 * acc_val:5.2f}% "
                f"(mejor {100 * mejor_val:5.2f}% en ep {mejor_epoca}) | {time.time() - t0:4.0f}s",
                flush=True,
            )

    return mejor_sd, mejor_val, historia


# ---------------------------------------------------------------------------
# 3. Ejecución del Paso 2
# ---------------------------------------------------------------------------

def main() -> int:
    evaluar.fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anchos", type=int, nargs=3, default=[10, 22, 40], metavar=("C1", "C2", "C3"))
    ap.add_argument("--bloques", type=int, default=3, help="Bloques Basic por etapa (default: 3).")
    ap.add_argument("--calib-imgs", type=int, default=640, help="Imágenes de train para medir activaciones.")
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.02, help="Max LR para fine-tuning (0.1 / 5).")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nombre", default="paso02_poda_directa")
    ap.add_argument(
        "--device-val",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Dispositivo para validar con esp-ppq al final (default: cpu para redondeo exacto).",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo de entrenamiento: {dev}")

    # 1. Cargar datos respetando val[:512] (calibración esp-ppq) vs val[512:] (selección)
    d = datos.cargar_splits()
    xtr = datos.normalizar(d["train"][0].to(dev))
    ytr = d["train"][1].to(dev)
    xva_eval = datos.normalizar(d["val"][0][evaluar.N_CALIB:].to(dev))
    yva_eval = d["val"][1][evaluar.N_CALIB:].to(dev)

    # 2. Cargar baseline y aplicar poda estructurada directa
    ck_base = torch.load(TP_DIR / "baseline_resnet56.pth", map_location=dev)
    base = modelos.construir(ck_base["cfg"]).to(dev)
    base.load_state_dict(ck_base["state_dict"])
    acc_base_val = evaluar_torch(base, xva_eval, yva_eval)

    anchos = (args.anchos[0], args.anchos[1], args.anchos[2])
    podado, cfg_podado, detalle = podar_resnet_estructurado(
        modelo_origen=base,
        cfg_origen=ck_base["cfg"],
        anchos_destino=anchos,
        bloques_destino=args.bloques,
        x_calib=xtr[:args.calib_imgs],
    )

    est = medir_estatico(podado)
    acc_post_poda = evaluar_torch(podado.to(dev), xva_eval, yva_eval)
    print(f"\n=== Poda directa aplicada: (16, 32, 64)x9 -> {anchos}x{args.bloques} ===")
    print(f"Bloques conservados por etapa: {detalle['bloques_elegidos']}")
    print(
        f"Estático -> Parámetros: {est['parametros']:,} | "
        f"MACs: {est['macs'] / 1e6:.2f} M | "
        f"Pico RAM: {evaluar.kb(est['pico_activaciones_bytes'])}"
    )
    print(
        f"Accuracy float en val[512:]: baseline {100 * acc_base_val:.2f}% "
        f"-> recién podado (sin FT) {100 * acc_post_poda:.2f}%"
    )

    # 3. Fine-tuning simple (sin KD todavía) guardando la mejor época en val[512:]
    print(f"\nIniciando fine-tuning simple ({args.epocas} épocas, lr={args.lr}, sin KD)...")
    mejor_sd, mejor_val, historia = entrenar_modelo(
        modelo=podado,
        xtr=xtr,
        ytr=ytr,
        xva=xva_eval,
        yva=yva_eval,
        epocas=args.epocas,
        lr=args.lr,
        wd=args.wd,
        bs=args.bs,
        teacher=None,
        alpha=0.0,
        prefijo=args.nombre,
    )

    # 4. Restaurar el mejor modelo en formato contiguo FP32 y exportar
    SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
    modelo_final = modelos.construir(cfg_podado)
    modelo_final.load_state_dict(mejor_sd)

    ruta_pth = SALIDAS_DIR / f"{args.nombre}.pth"
    ruta_onnx = SALIDAS_DIR / f"{args.nombre}.onnx"
    ruta_log = SALIDAS_DIR / f"{args.nombre}.log.json"

    torch.save({"cfg": cfg_podado, "state_dict": modelo_final.state_dict()}, ruta_pth)
    modelos.exportar_onnx(modelo_final, ruta_onnx)

    # 5. Validar en INT8 sobre val[512:] y registrar en historial.json
    res = validar_int8_en_val(ruta_onnx, device=args.device_val)
    res["acc_post_poda_sin_ft"] = round(acc_post_poda, 6)
    res["mejor_val_float_ft"] = round(mejor_val, 6)
    imprimir_resumen_val(res)
    registrar_historial(etiqueta=args.nombre, paso="paso02_poda_directa", resultado=res)

    ruta_log.write_text(
        json.dumps(
            {
                "cfg": cfg_podado,
                "args": {k: str(v) for k, v in vars(args).items()},
                "detalle_poda": detalle,
                "acc_base_val": round(acc_base_val, 6),
                "acc_post_poda_sin_ft": round(acc_post_poda, 6),
                "mejor_val_float_ft": round(mejor_val, 6),
                "historia": historia,
                "validacion_int8": res,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nArtefactos guardados en: {ruta_pth.name}, {ruta_onnx.name}, {ruta_log.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())