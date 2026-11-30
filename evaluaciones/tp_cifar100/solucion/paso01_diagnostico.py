"""
Paso 1 — Diagnóstico del Baseline (ResNet-56) y Validador en val.

Uso:
    # Diagnóstico completo del baseline + registro inicial en historial.json:
    PYTHONHASHSEED=0 uv run python solucion/paso01_diagnostico.py

    # En Colab con GPU para acelerar esp-ppq (aprox. 15 s):
    PYTHONHASHSEED=0 uv run python solucion/paso01_diagnostico.py --device cuda

    # Validar cualquier candidato .onnx futuro sobre val[512:] (sin tocar test):
    PYTHONHASHSEED=0 uv run python solucion/paso01_diagnostico.py --validar solucion/salidas/candidato.onnx
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch.nn as nn
from onnx import numpy_helper

TP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TP_DIR))

import datos  # noqa: E402
import evaluar  # noqa: E402
import modelos  # noqa: E402

SOLUCION_DIR = Path(__file__).resolve().parent
SALIDAS_DIR = SOLUCION_DIR / "salidas"
ESPDL_DIR = SALIDAS_DIR / "espdl"
HISTORIAL_JSON = SALIDAS_DIR / "historial.json"


# ---------------------------------------------------------------------------
# 1. Medición estática rápida (< 1 s) y desglose por etapa
# ---------------------------------------------------------------------------

def _cargar_onnx_simplificado(
    modelo_o_onnx: str | Path | onnx.ModelProto | nn.Module,
) -> tuple[onnx.ModelProto, list[str]]:
    if isinstance(modelo_o_onnx, nn.Module):
        with tempfile.TemporaryDirectory() as tmp:
            ruta_tmp = Path(tmp) / "tmp.onnx"
            modelos.exportar_onnx(copy.deepcopy(modelo_o_onnx), ruta_tmp)
            proto = onnx.load(str(ruta_tmp))
    elif isinstance(modelo_o_onnx, onnx.ModelProto):
        proto = modelo_o_onnx
    else:
        proto = onnx.load(str(modelo_o_onnx))

    errores = evaluar.verificar_interfaz(proto)
    proto = evaluar.simplificar(proto)
    malos = evaluar.ops_no_permitidos(proto)
    if malos:
        errores.append(f"ops no permitidos: {sorted(malos)}")
    return proto, errores


def medir_estatico(modelo_o_onnx: str | Path | onnx.ModelProto | nn.Module) -> dict:
    """Devuelve parámetros, MACs, pico de activaciones (y dónde ocurre) sin cuantizar."""
    proto, errores = _cargar_onnx_simplificado(modelo_o_onnx)
    shapes = evaluar._shapes(proto)
    pico_bytes, pico_en = evaluar.pico_activaciones(proto, shapes)
    return {
        "parametros": evaluar.contar_parametros(proto),
        "macs": evaluar.contar_macs(proto, shapes),
        "pico_activaciones_bytes": pico_bytes,
        "pico_en": pico_en,
        "errores": errores,
    }


def desglosar_por_etapa(modelo_o_onnx: str | Path | onnx.ModelProto | nn.Module) -> list[dict]:
    """Desglosa capas con peso, parámetros, MACs y pico de RAM viva por etapa del grafo."""
    proto, _ = _cargar_onnx_simplificado(modelo_o_onnx)
    shapes = evaluar._shapes(proto)
    g = proto.graph
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    nodos = [n for n in g.node if n.op_type != "Constant"]

    # Resolución espacial final (H, W) de cada bloque /features/features.{k}/
    fin_hw: dict[int, tuple[int, int]] = {}
    for n in nodos:
        m = re.match(r"^/features/features\.(\d+)/", n.name)
        if m and n.output:
            sh = shapes.get(n.output[0], [])
            if len(sh) == 4:
                fin_hw[int(m.group(1))] = (sh[2], sh[3])

    orden_res: dict[tuple[int, int], int] = {}
    for k in sorted(k for k in fin_hw if k >= 1):
        hw = fin_hw[k]
        if hw not in orden_res:
            orden_res[hw] = len(orden_res) + 1

    def nombre_etapa(nodo: onnx.NodeProto) -> str:
        m = re.match(r"^/features/features\.(\d+)/", nodo.name)
        if m:
            idx = int(m.group(1))
            if idx == 0:
                h, w = fin_hw.get(0, (32, 32))
                return f"Stem ({h}x{w})"
            hw = fin_hw.get(idx, (0, 0))
            num = orden_res.get(hw, 0)
            return f"Stage {num} ({hw[0]}x{hw[1]})"
        return "Clasificador (fc)"

    # Misma lógica exacta de buffers vivos que evaluar.pico_activaciones
    init_names = set(inits) | {o for n in g.node if n.op_type == "Constant" for o in n.output}

    def tam(t: str) -> int:
        return int(np.prod(shapes.get(t, [0])))

    raiz: dict[str, str] = {inp.name: inp.name for inp in g.input if inp.name not in init_names}
    for n in nodos:
        for o in n.output:
            if n.op_type in evaluar.OPS_EN_LUGAR and n.input and n.input[0] in raiz:
                raiz[o] = raiz[n.input[0]]
            else:
                raiz[o] = o

    ultimo: dict[str, int] = {}
    for i, n in enumerate(nodos):
        for t in n.input:
            if t in raiz:
                ultimo[raiz[t]] = max(ultimo.get(raiz[t], -1), i)
    for o in g.output:
        ultimo[raiz[o.name]] = len(nodos)

    definido: dict[str, int] = {
        r: -1 for r in raiz if raiz[r] == r and r not in {o for n in nodos for o in n.output}
    }
    for i, n in enumerate(nodos):
        for o in n.output:
            if raiz[o] == o:
                definido[o] = i

    etapas: dict[str, dict] = {}
    inits_vistos: set[str] = set()

    for i, n in enumerate(nodos):
        et = nombre_etapa(n)
        st = etapas.setdefault(
            et, {"etapa": et, "capas_con_peso": 0, "parametros": 0, "macs": 0, "pico_bytes": 0}
        )
        for inp in n.input:
            if inp in inits and inp not in inits_vistos and inits[inp].ndim > 0:
                inits_vistos.add(inp)
                st["parametros"] += int(inits[inp].size)

        if n.op_type == "Conv":
            w = inits.get(n.input[1])
            wshape = list(w.shape) if w is not None else shapes[n.input[1]]
            out = shapes[n.output[0]]
            st["macs"] += int(np.prod(out[1:])) * int(np.prod(wshape[1:]))
            st["capas_con_peso"] += 1
        elif n.op_type in ("Gemm", "MatMul"):
            a, out = shapes[n.input[0]], shapes[n.output[0]]
            k = a[-1]
            if n.op_type == "Gemm":
                trans_a = next((at.i for at in n.attribute if at.name == "transA"), 0)
                if trans_a:
                    k = a[0]
            st["macs"] += int(np.prod(out)) * int(k)
            st["capas_con_peso"] += 1

        if n.op_type not in evaluar.OPS_EN_LUGAR:
            vivos = sum(tam(b) for b, d in definido.items() if d < i and ultimo.get(b, -1) >= i)
            nuevos = sum(tam(o) for o in n.output if raiz[o] == o)
            st["pico_bytes"] = max(st["pico_bytes"], vivos + nuevos)

    return list(etapas.values())


# ---------------------------------------------------------------------------
# 2. Validador honesto en val[512:] y registro en historial.json
# ---------------------------------------------------------------------------

def validar_int8_en_val(ruta_onnx: str | Path, device: str = "cpu", verbose: bool = False) -> dict:
    """Calibra esp-ppq con val[:512] y mide accuracy float e INT8 en val[512:] (4488 imgs)."""
    ruta_onnx = Path(ruta_onnx)
    proto, errores = _cargar_onnx_simplificado(ruta_onnx)
    if errores:
        raise ValueError(f"Errores en {ruta_onnx}: {errores}")

    shapes = evaluar._shapes(proto)
    pico_bytes, pico_en = evaluar.pico_activaciones(proto, shapes)
    parametros = evaluar.contar_parametros(proto)
    macs = evaluar.contar_macs(proto, shapes)
    capas_peso = sum(1 for n in proto.graph.node if n.op_type in ("Conv", "Gemm", "MatMul"))

    d = datos.cargar_splits()
    xv_todo = datos.normalizar(d["val"][0])
    yv_todo = d["val"][1]

    xv_calib = xv_todo[:evaluar.N_CALIB]
    calib = [xv_calib[i:i + 32] for i in range(0, evaluar.N_CALIB, 32)]

    xv_eval = xv_todo[evaluar.N_CALIB:]
    yv_eval = yv_todo[evaluar.N_CALIB:]

    ESPDL_DIR.mkdir(parents=True, exist_ok=True)
    ruta_espdl = ESPDL_DIR / f"{ruta_onnx.stem}.espdl"

    with tempfile.TemporaryDirectory() as tmp:
        ruta_simpl = Path(tmp) / "simpl.onnx"
        onnx.save(proto, str(ruta_simpl))
        print(
            f"Cuantizando {ruta_onnx.name} con esp-ppq (calib={evaluar.N_CALIB}) y "
            f"evaluando en val[{evaluar.N_CALIB}:] ({len(xv_eval)} imgs, device={device})...",
            flush=True,
        )
        with evaluar.silencio(not verbose):
            graph = evaluar.cuantizar(ruta_simpl, ruta_espdl, calib, device)
            pesos_bytes = ruta_espdl.stat().st_size
            acc_int8 = evaluar.accuracy_ppq(graph, xv_eval, yv_eval, device)
            acc_float = evaluar.accuracy_float(ruta_simpl, xv_eval, yv_eval)

    r = {
        "modelo": ruta_onnx.name,
        "split_evaluado": f"val[{evaluar.N_CALIB}:] ({len(xv_eval)} imgs)",
        "device_val": device,
        "capas_con_peso": capas_peso,
        "parametros": parametros,
        "pesos_bytes": pesos_bytes,
        "overhead_espdl_bytes": pesos_bytes - parametros,
        "macs": macs,
        "pico_activaciones_bytes": pico_bytes,
        "pico_en": pico_en,
        "acc_float": round(acc_float, 6),
        "acc_int8": round(acc_int8, 6),
        "caida_int8_pts": round(100.0 * (acc_float - acc_int8), 2),
    }
    r["niveles_en_val"] = evaluar.niveles_cumplidos(r)
    r["compite_en_val"] = evaluar.compite(r)
    s = evaluar.score(r)
    r["score"] = round(s, 6) if s is not None else None
    return r


def registrar_historial(etiqueta: str, paso: str, resultado: dict) -> None:
    """Inserta o actualiza un experimento por su etiqueta en solucion/salidas/historial.json."""
    SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
    historial: list[dict] = []
    if HISTORIAL_JSON.exists():
        historial = json.loads(HISTORIAL_JSON.read_text(encoding="utf-8"))

    entrada = {"etiqueta": etiqueta, "paso": paso, **resultado}
    for idx, item in enumerate(historial):
        if item.get("etiqueta") == etiqueta:
            historial[idx] = entrada
            break
    else:
        historial.append(entrada)

    HISTORIAL_JSON.write_text(json.dumps(historial, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Reporte legible por consola
# ---------------------------------------------------------------------------

def imprimir_desglose(nombre: str, etapas: list[dict]) -> None:
    tot_params = sum(e["parametros"] for e in etapas) or 1
    tot_macs = sum(e["macs"] for e in etapas) or 1
    tot_capas = sum(e["capas_con_peso"] for e in etapas)
    max_pico = max((e["pico_bytes"] for e in etapas), default=0)

    print(f"\n=== Desglose por etapa: {nombre} ===")
    print(f"{'Etapa':<20} | {'Capas':>5} | {'Parámetros':>18} | {'MACs':>16} | {'Pico RAM viva':>13}")
    print("-" * 82)
    for e in etapas:
        p_pct = 100.0 * e["parametros"] / tot_params
        m_pct = 100.0 * e["macs"] / tot_macs
        print(
            f"{e['etapa']:<20} | {e['capas_con_peso']:>5d} | "
            f"{e['parametros']:>9,d} ({p_pct:>5.1f}%) | "
            f"{e['macs'] / 1e6:>6.2f} M ({m_pct:>5.1f}%) | "
            f"{evaluar.kb(e['pico_bytes']):>13}"
        )
    print("-" * 82)
    print(
        f"{'TOTAL / PICO MÁX':<20} | {tot_capas:>5d} | "
        f"{tot_params:>9,d} (100.0%) | "
        f"{tot_macs / 1e6:>6.2f} M (100.0%) | "
        f"{evaluar.kb(max_pico):>13}"
    )


def imprimir_resumen_val(r: dict) -> None:
    print(f"\n=== Validación en {r['split_evaluado']} [{r['modelo']}] ===")
    print(f"Capas con peso:        {r['capas_con_peso']}")
    print(f"Parámetros:            {r['parametros']:,}  (~{evaluar.kb(r['parametros'])} a 1 B/param)")
    print(
        f"Pesos (.espdl):        {evaluar.kb(r['pesos_bytes'])}  ({r['pesos_bytes']:,} B | "
        f"overhead metadatos+bias: {evaluar.kb(r['overhead_espdl_bytes'])})"
    )
    print(f"Pico de activaciones:  {evaluar.kb(r['pico_activaciones_bytes'])}  (en {r['pico_en']})")
    print(f"MACs:                  {r['macs'] / 1e6:.2f} M")
    print(f"Accuracy float (val):  {100 * r['acc_float']:.2f} %")
    print(
        f"Accuracy int8  (val):  {100 * r['acc_int8']:.2f} %  "
        f"(caída float->int8: {r['caida_int8_pts']:+.2f} pts | device={r['device_val']})"
    )
    print(f"Niveles (en val):      {', '.join(r['niveles_en_val']) or 'ninguno'}")
    print(f"Compite (en val):      {'sí' if r['compite_en_val'] else 'no'}")
    if r["score"] is not None:
        print(f"Score estimado:        {r['score']:.4f}")

    print("\n--- Chequeo contra reglas.json (evaluado en val[512:]) ---")
    for nombre, pmax, amax, mmax, accmin in evaluar.NIVELES:
        ok_p = "OK" if r["pesos_bytes"] <= pmax else f"FALLA (max {evaluar.kb(pmax)})"
        ok_a = "OK" if r["pico_activaciones_bytes"] <= amax else f"FALLA (max {evaluar.kb(amax)})"
        ok_m = "OK" if r["macs"] <= mmax else f"FALLA (max {mmax / 1e6:.1f} M)"
        ok_c = "OK" if r["acc_int8"] >= accmin else f"FALLA (min {100 * accmin:.1f}%)"
        print(f"  {nombre:<6} -> Pesos: {ok_p} | RAM: {ok_a} | MACs: {ok_m} | Acc INT8: {ok_c}")


def main() -> int:
    evaluar.fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--validar",
        type=Path,
        default=None,
        help="Ruta a un candidato .onnx a validar sobre val[512:] (por defecto diagnostica el baseline).",
    )
    ap.add_argument("--etiqueta", default=None, help="Nombre para guardar en historial.json.")
    ap.add_argument("--paso", default=None, help="Nombre del paso para historial.json.")
    ap.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="cpu (idéntico al evaluador oficial) o cuda (más rápido en Colab para iterar).",
    )
    ap.add_argument("--verbose", action="store_true", help="Mostrar log interno de esp-ppq.")
    args = ap.parse_args()

    ruta_onnx = args.validar if args.validar is not None else (TP_DIR / "baseline_resnet56.onnx")
    etiqueta = args.etiqueta or ruta_onnx.stem
    paso = args.paso or ("paso01_baseline" if args.validar is None else "validacion")

    etapas = desglosar_por_etapa(ruta_onnx)
    imprimir_desglose(ruta_onnx.name, etapas)

    res = validar_int8_en_val(ruta_onnx, device=args.device, verbose=args.verbose)
    imprimir_resumen_val(res)

    registrar_historial(etiqueta=etiqueta, paso=paso, resultado=res)
    print(f"\nRegistro guardado en: {HISTORIAL_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())