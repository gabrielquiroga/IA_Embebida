"""Figuras del tema extra "Achicar con factorización y recuperar con KD".

Genera, con el estilo oscuro de las diapos:
  - el diagrama del fine-tuning: el baseline es el profesor y el comprimido con Tucker-2 es el alumno;
  - las curvas de accuracy contra época de fine-tuning de cada variante (media ± desvío entre semillas).

Lee examples/factorizacion_kd/outputs/factorizacion_kd.json (script01.py).

Uso (desde presentations/):
    uv run --no-project --with matplotlib --with numpy python scripts/factorizacion_kd_figuras.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
FIGURAS = ROOT / "presentations" / "figures"
SALIDAS = ROOT / "examples" / "factorizacion_kd" / "outputs"

BG = "#282a36"
GRID = "#44475a"
FG = "white"
VERDE, NARANJA, CIAN, ROSA, VIOLETA = "#50fa7b", "#ffb86c", "#8be9fd", "#ff79c6", "#bd93f9"


# ---------------------------------------------------------------------------
# Esqueleto (igual que kd_figuras.py)
# ---------------------------------------------------------------------------

def ejes(ax, xlabel, ylabel):
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=FG, labelsize=10)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_xlabel(xlabel, color=FG, fontsize=12)
    ax.set_ylabel(ylabel, color=FG, fontsize=12)


def lienzo(ax):
    """Ejes sin marcas, para diagramas."""
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")


def leyenda(ax, **kw):
    ax.legend(fontsize=9, facecolor=GRID, edgecolor=GRID, labelcolor=FG, **kw)


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(FIGURAS / nombre, dpi=150, facecolor=BG)
    plt.close(fig)
    print(f"Figura guardada en: presentations/figures/{nombre}")


def texto(ax, x, y, s, color=FG, size=13, **kw):
    ax.text(x, y, s, color=color, fontsize=size, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), **kw)


def caja(ax, cx, cy, w, h, s, color, size=11, alfa=0.22, borde=None):
    """Caja redondeada centrada en (cx, cy) con texto."""
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                facecolor=to_rgba(color, alfa), edgecolor=borde or color, linewidth=1.8))
    texto(ax, cx, cy, s, FG, size)


def flecha(ax, p0, p1, color=FG, ls="-", lw=1.8, estilo="-|>"):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle=estilo, color=color, lw=lw, linestyle=ls,
                                                      shrinkA=0, shrinkB=0, mutation_scale=16))


def media_std(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def figura_diagrama():
    """Baseline → Tucker-2 → fine-tuning con el baseline como profesor (pérdidas en salidas y capas)."""
    fig, ax = plt.subplots(figsize=(12, 5.2), facecolor=BG)
    lienzo(ax)
    yp, ya = 7.6, 2.0
    xs = [7.4, 11.6, 15.8, 20.2]
    caja(ax, 2.4, yp, 3.8, 2.0, "Baseline\nentrenado", VIOLETA, 12)
    caja(ax, 2.4, ya, 3.8, 2.0, "Comprimido\n(Tucker-2)", VERDE, 12)
    flecha(ax, (2.4, yp - 1.0), (2.4, ya + 1.0), NARANJA, lw=2.4)
    texto(ax, 2.7, 4.8, "se factorizan\nconv2 y conv3", NARANJA, 11, ha="left")
    nombres_p = ["conv1\n1→16", "conv2\n16→32", "conv3\n32→64", "Salidas"]
    nombres_a = ["conv1\n(sin factorizar)", "conv2\n1×1 · núcleo · 1×1", "conv3\n1×1 · núcleo · 1×1", "Salidas"]
    for i, x in enumerate(xs):
        caja(ax, x, yp, 3.6, 1.8, nombres_p[i], VIOLETA, 11)
        caja(ax, x, ya, 3.6, 1.8, nombres_a[i], VERDE, 10.5)
        if i < 3:
            flecha(ax, (x + 1.8, yp), (xs[i + 1] - 1.8, yp), VIOLETA)
            flecha(ax, (x + 1.8, ya), (xs[i + 1] - 1.8, ya), VERDE)
    for i, x in enumerate(xs):
        col = ROSA if i < 3 else NARANJA
        flecha(ax, (x, yp - 0.9), (x, ya + 0.9), col, ls="--")
        texto(ax, x, 4.8, "MSE de\nactivaciones" if i < 3 else "KL × T²\nde salidas", col, 10.5,
              bbox=dict(facecolor=BG, edgecolor="none", pad=3))
    texto(ax, 12, 9.4, "Fine-tuning: el baseline es el profesor (congelado) y el comprimido, entero, es el alumno",
          FG, 12)
    ax.set_xlim(0, 24)
    ax.set_ylim(0.4, 10.2)
    guardar(fig, "fkd-diagrama.png")


def figura_curvas(rec):
    """Accuracy contra época de fine-tuning del modelo comprimido con Tucker-2, según la pérdida."""
    orden = [("etiquetas", "Solo etiquetas", CIAN), ("salidas", "KD por salidas", VERDE),
             ("salidas_activaciones", "KD por salidas + activaciones", ROSA),
             ("sin_etiquetas", "KD sin etiquetas", NARANJA)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG, gridspec_kw={"width_ratios": [1, 1]})
    base = np.mean(rec["baseline"]["acc_ft"]) * 100
    sin_ft = rec["comprimido"]["acc_sin_ft"] * 100
    curvas = {k: np.array(rec["variantes"][k]["curvas"]) * 100 for k, _, _ in orden if k in rec["variantes"]}
    n_ep = next(iter(curvas.values())).shape[1] - 1
    for ax, zoom in zip(axes, (False, True)):
        desde = 1 if zoom else 0   # el zoom no dibuja la época 0, así no queda un tramo cortado
        for k, nombre, col in orden:
            if k not in curvas:
                continue
            c = curvas[k][:, desde:]
            m = c.mean(axis=0)
            s = c.std(axis=0, ddof=1) if len(c) > 1 else np.zeros_like(m)
            ep = np.arange(desde, desde + len(m))
            ax.plot(ep, m, color=col, linewidth=2.3, marker="o", markersize=4, label=nombre if not zoom else None)
            ax.fill_between(ep, m - s, m + s, color=col, alpha=0.25)
        ax.axhline(base, color=VIOLETA, linestyle="--", linewidth=1.8,
                   label=f"Baseline + FT ({base:.1f} %)" if not zoom else None)
        if not zoom:
            ax.axhline(sin_ft, color=FG, linestyle=":", linewidth=1.8, label=f"Comprimido sin FT ({sin_ft:.1f} %)")
        ejes(ax, "Época de fine-tuning", "Accuracy de test (%)")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        if zoom:
            bajo = min(c[:, 1:].mean(axis=0).min() for c in curvas.values())
            y0, y1 = np.floor(bajo) - 0.5, np.ceil(base) + 0.5
            ax.set_xlim(0.7, n_ep + 0.9)
            ax.set_ylim(y0, y1)
            ax.set_title(f"Zoom: épocas 1 a {n_ep}", color=FG, fontsize=12)
            # Rótulos con el valor final, separados al menos un 4 % del alto del eje (de arriba hacia abajo)
            finales = sorted(((c[:, -1].mean(), k) for k, c in curvas.items()), reverse=True)
            sep, y_prev = 0.04 * (y1 - y0), None
            colores = {k: col for k, _, col in orden}
            for fin, k in finales:
                y = fin if y_prev is None else min(fin, y_prev - sep)
                ax.text(n_ep + 0.12, y, f"{fin:.1f} %", color=colores[k], fontsize=10, ha="left", va="center")
                y_prev = y
        else:
            ax.set_title("Media ± desvío entre 3 semillas", color=FG, fontsize=12)
            leyenda(ax, loc="center right")
    guardar(fig, "fkd-curvas.png")


def main():
    figura_diagrama()
    figura_curvas(json.loads((SALIDAS / "factorizacion_kd.json").read_text()))


if __name__ == "__main__":
    main()
