"""Figuras de la sección "Knowledge distillation".

Genera, con el estilo oscuro de las diapos:
  - diagramas: la idea (profesor grande y alumno chico), la pérdida de KD y la imitación de una capa
    intermedia (hint);
  - con los datos de script01 (KD por salidas, Fashion MNIST): etiquetas duras contra probabilidades del
    profesor, efecto de la temperatura, magnitud del gradiente con y sin T² y accuracy de los alumnos sin y
    con KD;
  - con los datos de script02 (KD por salidas, CIFAR-100): diferencia de KD contra CE por alumno, con 5 000
    y con 50 000 imágenes;
  - con los datos de script03 (KD por activaciones): mapas de atención y accuracy de las cuatro variantes.

Los resultados se muestran como media ± desvío entre semillas (ddof = 1), con los puntos de cada semilla.
Leen los resultados de los ejemplos:
  examples/knowledge_distillation/outputs/kd_salidas.json      (script01.py)
  examples/knowledge_distillation/outputs/kd_cifar100.json     (script02.py)
  examples/knowledge_distillation/outputs/kd_activaciones.json (script03.py)

Uso (desde presentations/):
    uv run --no-project --with matplotlib --with numpy python scripts/kd_figuras.py
"""

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
FIGURAS = ROOT / "presentations" / "figures"
SALIDAS = ROOT / "examples" / "knowledge_distillation" / "outputs"

BG = "#282a36"
GRID = "#44475a"
FG = "white"
VERDE, NARANJA, CIAN, ROSA, VIOLETA = "#50fa7b", "#ffb86c", "#8be9fd", "#ff79c6", "#bd93f9"
CLASES = ["Remera", "Pantalón", "Pullover", "Vestido", "Abrigo", "Sandalia", "Camisa", "Zapatilla", "Bolso", "Bota"]


# ---------------------------------------------------------------------------
# Esqueleto (igual que factorizacion_figuras.py)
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


def miles(n):
    return f"{n:,}".replace(",", " ")


def pct(x, dec=1):
    """Fracción → porcentaje con espacio antes del %."""
    return f"{100 * x:.{dec}f} %"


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


def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def media_std(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def barra(ax, x, valores, color, ancho, etiqueta=None, escala=100, formato="{:.1f} %", margen=0.35):
    """Barra con la media, desvío entre semillas y un punto por semilla (por defecto, en %)."""
    m, s = media_std(valores)
    ax.bar(x, escala * m, ancho, color=color, alpha=0.85, label=etiqueta, zorder=2)
    ax.errorbar(x, escala * m, yerr=escala * s, color=FG, capsize=5, linewidth=1.8, zorder=4)
    rng = np.random.default_rng(0)
    ax.scatter(x + rng.uniform(-0.04, 0.04, len(valores)), escala * np.asarray(valores), s=18, color=BG,
               edgecolor=FG, linewidth=0.8, zorder=5)
    ax.text(x, escala * (m + s) + margen, formato.format(escala * m), color=FG, ha="center", fontsize=10, zorder=6)


def figura_sin_con(bloque, titulo, ylim, nombre, profesor_acc=None):
    """Barras sin KD / con KD para la CNN chica y el MLP (opcional: línea del profesor)."""
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=BG)
    for i, k in enumerate(("cnn_chica", "mlp")):
        barra(ax, i - 0.2, bloque[k]["sin_kd"], CIAN, 0.36, "Sin KD" if i == 0 else None)
        barra(ax, i + 0.2, bloque[k]["con_kd"], VERDE, 0.36, "Con KD" if i == 0 else None)
    if profesor_acc is not None:
        ax.axhline(100 * profesor_acc, color=VIOLETA, linestyle="--", linewidth=1.8,
                   label=f"Profesor ({pct(profesor_acc, 2)})")
    ejes(ax, "", "Accuracy de test (%)")
    ax.set_xticks([0, 1], ["CNN chica", "MLP"], fontsize=12)
    ax.set_ylim(*ylim)
    ax.set_title(titulo, color=FG, fontsize=11)
    leyenda(ax, loc="upper right")
    guardar(fig, nombre)


# ---------------------------------------------------------------------------
# Diagramas
# ---------------------------------------------------------------------------

def figura_idea(sal):
    """Profesor grande y alumno chico reciben la misma entrada; el alumno imita las salidas del profesor."""
    camisa = np.array(sal["ejemplos"][0]["imagen"])
    p, a = sal["profesor"], sal["alumnos"]["cnn_chica"]
    fig, ax = plt.subplots(figsize=(11, 4.4), facecolor=BG)
    lienzo(ax)
    ax.imshow(camisa, cmap="gray", extent=(0.5, 3.5, 2.5, 5.5), zorder=2)
    ax.add_patch(plt.Rectangle((0.5, 2.5), 3, 3, fill=False, edgecolor=CIAN, linewidth=1.8))
    texto(ax, 2, 1.8, "Misma entrada", CIAN, 12)
    caja(ax, 9, 6.4, 5.6, 3.0, f"Profesor\n{miles(p['params'])} parámetros\n{p['macs'] / 1e6:.1f} M MACs",
         VIOLETA, 12)
    caja(ax, 9, 1.6, 3.8, 2.0, f"Alumno\n{miles(a['params'])} parámetros\n{a['macs'] / 1e6:.2f} M MACs",
         VERDE, 12)
    flecha(ax, (3.6, 4.6), (6.1, 6.0), CIAN)
    flecha(ax, (3.6, 3.4), (7.0, 2.0), CIAN)
    caja(ax, 16.8, 6.4, 5.2, 2.0, "Salidas del profesor\n(probabilidades suaves)", VIOLETA, 11)
    caja(ax, 16.8, 1.6, 5.2, 2.0, "Salidas del alumno", VERDE, 11)
    flecha(ax, (11.8, 6.4), (14.2, 6.4), VIOLETA)
    flecha(ax, (10.9, 1.6), (14.2, 1.6), VERDE)
    flecha(ax, (16.8, 5.3), (16.8, 2.7), NARANJA, lw=2.4)
    texto(ax, 17.2, 4.0, "el alumno aprende\na imitarlas", NARANJA, 11, ha="left")
    ax.set_xlim(0, 20)
    ax.set_ylim(0.2, 8.4)
    guardar(fig, "kd-idea.png")


def figura_perdida():
    """Bloques de la pérdida de KD: término blando (KL × T²) más término duro (CE) con peso α."""
    fig, ax = plt.subplots(figsize=(12, 5.4), facecolor=BG)
    lienzo(ax)
    caja(ax, 1.8, 6.3, 2.6, 1.2, "Entrada x", CIAN)
    caja(ax, 6.0, 8.2, 3.2, 1.4, "Profesor\n(congelado)", VIOLETA)
    caja(ax, 6.0, 4.6, 3.2, 1.4, "Alumno", VERDE)
    flecha(ax, (3.1, 6.7), (4.4, 7.8), CIAN)
    flecha(ax, (3.1, 5.9), (4.4, 5.0), CIAN)
    caja(ax, 11.2, 8.2, 3.8, 1.4, "softmax(zₚ / T)", VIOLETA)
    caja(ax, 11.2, 4.6, 3.8, 1.4, "softmax(zₐ / T)", VERDE)
    flecha(ax, (7.6, 8.2), (9.3, 8.2), VIOLETA)
    flecha(ax, (7.6, 4.6), (9.3, 4.6), VERDE)
    texto(ax, 8.45, 8.85, "zₚ", VIOLETA, 15)
    texto(ax, 8.45, 5.25, "zₐ", VERDE, 15)
    caja(ax, 16.4, 6.4, 3.6, 1.8, "KL × T²\n(pérdida blanda)", NARANJA, 11)
    flecha(ax, (13.1, 8.0), (14.6, 6.9), VIOLETA)
    flecha(ax, (13.1, 4.8), (14.6, 5.9), VERDE)
    caja(ax, 11.2, 1.6, 3.8, 1.4, "softmax(zₐ)   (T = 1)", VERDE)
    flecha(ax, (6.4, 3.9), (9.6, 2.2), VERDE)
    caja(ax, 16.4, 3.0, 3.6, 1.8, "Entropía cruzada\n(pérdida dura)", ROSA, 11)
    flecha(ax, (13.1, 1.9), (14.6, 2.7), VERDE)
    caja(ax, 16.4, 0.5, 3.6, 0.9, "Etiqueta y", CIAN, 11)
    flecha(ax, (16.4, 0.95), (16.4, 2.1), CIAN)
    caja(ax, 21.6, 4.7, 3.8, 2.6, "Pérdida total\nα · T² · KL\n+ (1 − α) · CE", FG, 11, alfa=0.12)
    flecha(ax, (18.2, 6.2), (19.7, 5.4), NARANJA)
    flecha(ax, (18.2, 3.2), (19.7, 4.0), ROSA)
    ax.set_xlim(-0.2, 24)
    ax.set_ylim(-0.3, 9.4)
    guardar(fig, "kd-perdida.png")


def figura_hint(act):
    """Profesor y alumno capa por capa; el alumno imita conv2 a través de un proyector 1×1."""
    fp, fa = act["config"]["forma_profesor"], act["config"]["forma_alumno"]
    fig, ax = plt.subplots(figsize=(12, 5.2), facecolor=BG)
    lienzo(ax)
    xs = [6.8, 11.2, 15.6, 20.2]
    yp, ya = 7.8, 2.6
    caja(ax, 2.2, 5.2, 3.2, 1.6, "Entrada\n1×28×28", CIAN)
    nombres_p = ["conv1\n32 canales", f"conv2\n{fp[0]}×{fp[1]}×{fp[2]}", "conv3\n128 canales", "Salidas\n(2 lineales)"]
    nombres_a = ["conv1\n8 canales", f"conv2\n{fa[0]}×{fa[1]}×{fa[2]}", "conv3\n32 canales", "Salida\n(1 lineal)"]
    for i, x in enumerate(xs):
        ros = i == 1
        caja(ax, x, yp, 3.4, 1.8, nombres_p[i], ROSA if ros else VIOLETA, 11, alfa=0.35 if ros else 0.22)
        caja(ax, x, ya, 3.4, 1.8, nombres_a[i], ROSA if ros else VERDE, 11, alfa=0.35 if ros else 0.22)
        if i < 3:
            flecha(ax, (x + 1.7, yp), (xs[i + 1] - 1.7, yp), VIOLETA)
            flecha(ax, (x + 1.7, ya), (xs[i + 1] - 1.7, ya), VERDE)
    flecha(ax, (3.8, 5.8), (xs[0] - 1.7, yp), CIAN)
    flecha(ax, (3.8, 4.6), (xs[0] - 1.7, ya), CIAN)
    texto(ax, 4.9, 9.3, f"Profesor ({miles(act['profesor']['params'])} parámetros)", VIOLETA, 12, ha="left")
    texto(ax, 4.9, 0.8, f"Alumno ({miles(act['alumno']['params'])} parámetros)", VERDE, 12, ha="left")
    x = xs[1]
    caja(ax, x, 5.2, 3.8, 1.5, f"Proyector 1×1\n{fa[0]} → {fp[0]} canales", NARANJA, 11)
    flecha(ax, (x, ya + 0.9), (x, 5.2 - 0.75), VERDE)
    # La pérdida va del profesor (congelado) hacia el alumno: una sola punta, hacia el proyector.
    flecha(ax, (x, yp - 0.9), (x, 5.2 + 0.75), ROSA, ls="--")
    texto(ax, x + 2.3, 6.3, "pérdida de\nactivaciones", ROSA, 11, ha="left")
    texto(ax, x + 2.3, 4.1, f"el proyector ({miles(act['proyector_params'])} parámetros)\nse entrena y se descarta",
          NARANJA, 12, ha="left")
    ax.set_xlim(0, 24)
    ax.set_ylim(0.2, 10)
    guardar(fig, "kd-hint.png")


# ---------------------------------------------------------------------------
# script01: KD por salidas
# ---------------------------------------------------------------------------

def figura_etiquetas(sal):
    """La camisa: etiqueta one-hot contra las probabilidades (T = 1) del profesor."""
    ej = sal["ejemplos"][0]
    p = softmax(ej["logits_profesor"])
    onehot = np.zeros(10)
    onehot[ej["clase"]] = 1
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=BG, gridspec_kw={"width_ratios": [1, 3.2]})
    a0.imshow(ej["imagen"], cmap="gray")
    a0.set_xticks([])
    a0.set_yticks([])
    a0.set_title(f"Entrada: {ej['nombre']}", color=FG, fontsize=12)
    x = np.arange(10)
    a1.bar(x - 0.2, onehot, 0.4, color=VIOLETA, label="Etiqueta (one-hot)")
    a1.bar(x + 0.2, p, 0.4, color=VERDE, label="Probabilidades del profesor (T = 1)")
    ejes(a1, "", "Probabilidad")
    a1.set_xticks(x, CLASES, rotation=35, ha="right")
    a1.set_ylim(0, 1.08)
    leyenda(a1, loc="upper left")
    guardar(fig, "kd-etiquetas.png")


def figura_temperatura(sal):
    """Las mismas probabilidades del profesor con T = 1, 4 y 8."""
    ej = sal["ejemplos"][0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), facecolor=BG, sharey=True)
    x = np.arange(10)
    for ax, T in zip(axes, (1, 4, 8)):
        p = softmax(ej["logits_profesor"], T)
        ax.bar(x, p, color=VERDE, width=0.7)
        ejes(ax, "", "Probabilidad" if T == 1 else "")
        ax.set_xticks(x, CLASES, rotation=60, ha="right", fontsize=9)
        ax.set_title(f"T = {T}", color=FG, fontsize=13)
        ax.set_ylim(0, 1.0)
    guardar(fig, "kd-temperatura.png")


def figura_t2(sal):
    """Norma del gradiente del término blando respecto de los logits del alumno, con y sin T²."""
    zp = np.array(sal["ejemplos"][0]["logits_profesor"])
    rng = np.random.default_rng(0)
    ruido = rng.normal(0, 1.5, (200, 10))
    Ts = np.linspace(1, 10, 60)
    sin, con = [], []
    for T in Ts:
        pp = softmax(zp, T)
        pa = softmax(zp + ruido, T)
        d = pa - pp
        sin.append(np.linalg.norm(d / T, axis=1).mean())    # ∂KL/∂zₐ = (pₐ − pₚ) / T
        con.append(np.linalg.norm(T * d, axis=1).mean())    # ∂(T²·KL)/∂zₐ = T · (pₐ − pₚ)
    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=BG)
    ax.plot(Ts, sin, color=ROSA, linewidth=2.5, label="KL sin T²")
    ax.plot(Ts, con, color=VERDE, linewidth=2.5, label="T² · KL")
    ax.set_yscale("log")
    ejes(ax, "Temperatura T", "Norma del gradiente (escala log)")
    ax.set_title("Gradiente del término blando respecto de zₐ\n"
                 "(alumno simulado: logits del profesor + ruido N(0, 1.5²), media de 200 sorteos)",
                 color=FG, fontsize=11)
    ax.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.minorticks_off()
    leyenda(ax, loc="center right")
    guardar(fig, "kd-t2.png")


def figura_salidas(sal):
    """Accuracy de cada alumno sin y con KD por salidas, con la línea del profesor."""
    figura_sin_con(sal["alumnos"], "Media ± desvío entre 3 semillas (puntos: cada semilla)", (80, 96),
                   "kd-salidas.png", profesor_acc=sal["profesor"]["acc"])


# ---------------------------------------------------------------------------
# script02: KD por salidas en CIFAR-100
# ---------------------------------------------------------------------------

NOMBRES_C100 = {"resnet20": "ResNet-20", "resnet8": "ResNet-8", "cnn_32_64_128": "CNN 32-64-128",
                "cnn_16_32_64": "CNN 16-32-64"}


def figura_c100_diferencias(c100, pares, titulo, ylim, nombre):
    """KD menos CE con los mismos datos, por alumno, en puntos de accuracy.

    Barra: media de las diferencias por semilla (cada semilla de KD contra la misma semilla de CE, que
    parte de los mismos pesos y ve los batches en el mismo orden); línea: desvío; puntos: cada semilla.
    """
    alumnos = list(c100["alumnos"])
    ancho = 0.8 / len(pares)
    fig, ax = plt.subplots(figsize=(10, 4.4), facecolor=BG)
    rng = np.random.default_rng(0)
    for i, a in enumerate(alumnos):
        v = c100["alumnos"][a]["variantes"]
        for j, (kd, ce, color, etiqueta) in enumerate(pares):
            x = i + (j - (len(pares) - 1) / 2) * ancho
            d = 100 * (np.array(v[kd]["acc"]) - np.array(v[ce]["acc"]))
            m, s = media_std(d / 100)
            m, s = 100 * m, 100 * s
            ax.bar(x, m, ancho * 0.9, color=color, alpha=0.85, label=etiqueta if i == 0 else None, zorder=2)
            ax.errorbar(x, m, yerr=s, color=FG, capsize=5, linewidth=1.8, zorder=4)
            ax.scatter(x + rng.uniform(-0.03, 0.03, len(d)), d, s=18, color=BG, edgecolor=FG, linewidth=0.8, zorder=5)
            arriba = m >= 0
            # Las accuracies tienen 2 decimales en %: redondear desde ahí (6.35 → 6.4, no 6.3 por el float).
            m1 = Decimal(f"{m:.2f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            ax.text(x, m + (s + 0.25 if arriba else -s - 0.25), f"{m1:+}".replace("-", "−"), color=FG, ha="center",
                    va="bottom" if arriba else "top", fontsize=10, zorder=6)
    ax.axhline(0, color=FG, linewidth=1.2, zorder=3)
    ejes(ax, "", "KD − CE (puntos de accuracy)")
    ax.set_xticks(range(len(alumnos)), [f"{NOMBRES_C100[a]}\n{miles(c100['alumnos'][a]['params'])} parámetros"
                                        for a in alumnos], fontsize=11)
    ax.set_ylim(*ylim)
    ax.set_title(titulo, color=FG, fontsize=11)
    leyenda(ax, loc="lower left" if ylim[0] < -1 else "upper right")
    guardar(fig, nombre)


def figura_c100_pocos(c100):
    figura_c100_diferencias(c100, [("kd_pocos", "ce_pocos", VERDE, "KD con T = 4, α = 0.9")],
                            "5 000 imágenes (50 por clase): KD − CE, 3 semillas", (0, 9.5), "kd-cifar100_pocos.png")


def figura_c100_todos(c100):
    figura_c100_diferencias(c100, [("kd_todos_t4", "ce_todos", ROSA, "KD con T = 4, α = 0.9"),
                                   ("kd_todos_t2", "ce_todos", VERDE, "KD con T = 2, α = 0.5")],
                            "50 000 imágenes: KD − CE, 3 semillas", (-6.5, 2.5), "kd-cifar100_todos.png")


# ---------------------------------------------------------------------------
# script03: KD por activaciones
# ---------------------------------------------------------------------------

def figura_mapas(act):
    """Mapas de atención de conv2 para una camisa: profesor, alumno sin KD y alumno con KD por activaciones."""
    m = act["mapas"]
    par = {k: np.mean(v["parecido"]) for k, v in act["variantes"].items()}
    paneles = [("Imagen", m["imagen"], "gray"), ("Profesor", m["profesor"], "inferno"),
               (f"Alumno sin KD\nparecido {par['sin_kd']:.2f}", m["sin_kd"], "inferno"),
               (f"Alumno con KD por activaciones\nparecido {par['activaciones']:.2f}", m["activaciones"], "inferno")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), facecolor=BG)
    for ax, (t, a, cm) in zip(axes, paneles):
        ax.imshow(np.array(a), cmap=cm)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(t, color=FG, fontsize=11, pad=8)
    # "parecido" es el coseno medio sobre todo el test, promedio de 3 semillas (lo aclara la diapo).
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.02, wspace=0.06)
    fig.savefig(FIGURAS / "kd-mapas.png", dpi=150, facecolor=BG)
    plt.close(fig)
    print("Figura guardada en: presentations/figures/kd-mapas.png")


def figura_activaciones(act):
    """Accuracy y parecido de los mapas de atención de las cuatro variantes."""
    orden = [("sin_kd", "Sin KD", CIAN), ("salidas", "KD por\nsalidas", VERDE),
             ("activaciones", "KD por\nactivaciones", ROSA), ("salidas_activaciones", "Salidas +\nactivaciones", NARANJA)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=BG)
    for i, (k, _, col) in enumerate(orden):
        barra(a1, i, act["variantes"][k]["acc"], col, 0.6)
        barra(a2, i, act["variantes"][k]["parecido"], col, 0.6, escala=1, formato="{:.2f}", margen=0.02)
    a1.axhline(100 * act["profesor"]["acc"], color=VIOLETA, linestyle="--", linewidth=1.8,
               label=f"Profesor ({pct(act['profesor']['acc'], 2)})")
    ejes(a1, "", "Accuracy de test (%)")
    ejes(a2, "", "Parecido con el profesor")
    for ax in (a1, a2):
        ax.set_xticks(range(4), [n for _, n, _ in orden], fontsize=10)
    a1.set_ylim(80, 96)
    a2.set_ylim(0, 1.08)
    a1.set_title("Accuracy", color=FG, fontsize=12)
    a2.set_title("Parecido en conv2 (coseno)", color=FG, fontsize=12)
    leyenda(a1, loc="upper right")
    guardar(fig, "kd-activaciones.png")


def main():
    sal = json.loads((SALIDAS / "kd_salidas.json").read_text())
    act = json.loads((SALIDAS / "kd_activaciones.json").read_text())
    c100 = json.loads((SALIDAS / "kd_cifar100.json").read_text())
    figura_idea(sal)
    figura_perdida()
    figura_hint(act)
    figura_etiquetas(sal)
    figura_temperatura(sal)
    figura_t2(sal)
    figura_salidas(sal)
    figura_c100_pocos(c100)
    figura_c100_todos(c100)
    figura_mapas(act)
    figura_activaciones(act)


if __name__ == "__main__":
    main()
