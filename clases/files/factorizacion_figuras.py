"""Figuras de la sección "Factorización".

Genera, con el estilo oscuro de las diapos:
  - diagramas: W ≈ U·V con celdas, una capa densa como dos capas (conexiones = MACs),
    la SVD con lo que se conserva al truncar, la SVD truncada a distintos k (a escala),
    el kernel 4D de una conv, Tucker de un tensor 3D y un kernel separable (Sobel = columna × fila);
  - la SVD de una foto (la del gato de la demo de la clase 1): energía vs. k y la foto
    reconstruida a distintos rangos;
  - el espectro de la primera capa del MLP (energía acumulada, pesos iniciales vs. entrenados);
  - accuracy, MACs y parámetros vs. rango de la SVD en el MLP;
  - accuracy vs. MACs de las convoluciones factorizadas.
Las tres últimas leen los resultados de los ejemplos:
  examples/factorization/outputs/svd_resultados.json   (script01.py)
  examples/factorization/outputs/convs_resultados.json (script02.py)

Uso (desde presentations/):
    uv run --no-project --with matplotlib --with numpy --with pillow python scripts/factorizacion_figuras.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FIGURAS = ROOT / "presentations" / "figures"
SALIDAS = ROOT / "examples" / "factorization" / "outputs"
FOTO = ROOT / "examples" / "esp32-pipelines" / "demo" / "imagenes" / "gato.png"

BG = "#282a36"
GRID = "#44475a"
FG = "white"
VERDE, NARANJA, CIAN, ROSA, VIOLETA = "#50fa7b", "#ffb86c", "#8be9fd", "#ff79c6", "#bd93f9"
K_FOTO = [2, 8, 24]


def ejes(ax, xlabel, ylabel):
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.6)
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


def matriz(ax, x, y, filas, cols, color, alfa=None, celda=1.0):
    """Grilla de filas × cols celdas con la esquina superior izquierda en (x, y).
    `alfa` puede ser una matriz filas × cols con la opacidad de cada celda."""
    for i in range(filas):
        for j in range(cols):
            a = 0.55 if alfa is None else alfa[i][j]
            ax.add_patch(Rectangle((x + j * celda, y - (i + 1) * celda), celda, celda,
                                   facecolor=color, alpha=a, edgecolor=BG, linewidth=1.2))
    ax.add_patch(Rectangle((x, y - filas * celda), cols * celda, filas * celda,
                           fill=False, edgecolor=color, linewidth=1.5))


def texto(ax, x, y, s, color=FG, size=13, **kw):
    ax.text(x, y, s, color=color, fontsize=size, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), **kw)


def figura_rango_bajo():
    """W (8×6) ≈ U (8×2) · V (2×6), celda por celda."""
    fig, ax = plt.subplots(figsize=(10, 3.6), facecolor=BG)
    lienzo(ax)
    matriz(ax, 0, 8, 8, 6, CIAN)
    texto(ax, 3, -0.9, "W  (m × n)", CIAN, 14)
    texto(ax, 3, -1.8, "8 × 6 = 48 valores", FG, 12)
    texto(ax, 7.2, 4, "≈", FG, 30)
    matriz(ax, 8.4, 8, 8, 2, VERDE)
    texto(ax, 9.4, -0.9, "U  (m × r)", VERDE, 14)
    texto(ax, 9.4, -1.8, "8 × 2 = 16", FG, 12)
    texto(ax, 11.2, 7, "·", FG, 30)
    matriz(ax, 12.2, 8, 2, 6, NARANJA)
    texto(ax, 15.2, 5.2, "V  (r × n)", NARANJA, 14)
    texto(ax, 15.2, 4.3, "2 × 6 = 12", FG, 12)
    texto(ax, 15.2, 1.4, "r = 2:  16 + 12 = 28 valores\nen lugar de 48", FG, 13)
    ax.set_xlim(-0.5, 19)
    ax.set_ylim(-2.4, 8.4)
    guardar(fig, "factorizacion-rango_bajo.png")


def capa(ax, xs, ns, colores, etiquetas, titulo):
    """Diagrama de neuronas: una columna por vector, todas las conexiones entre columnas vecinas."""
    ys = [np.linspace(-(n - 1) / 2, (n - 1) / 2, n) for n in ns]
    conexiones = 0
    for a in range(len(xs) - 1):
        for y0 in ys[a]:
            for y1 in ys[a + 1]:
                ax.plot([xs[a], xs[a + 1]], [y0, y1], color="#6272a4", linewidth=0.9, zorder=1)
                conexiones += 1
    for x, yy, c, e in zip(xs, ys, colores, etiquetas):
        ax.scatter([x] * len(yy), yy, s=260, color=c, zorder=2, edgecolor=BG)
        texto(ax, x, -3.9, e, c, 12)
    texto(ax, (xs[0] + xs[-1]) / 2, 3.7, titulo, FG, 13)
    return conexiones


def figura_dos_capas():
    """Linear(6→5) vs. Linear(6→2) + Linear(2→5): cada conexión es un MAC."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=BG)
    for ax in (a1, a2):
        lienzo(ax)
        ax.set_xlim(-0.8, 4.8)
        ax.set_ylim(-4.8, 4.3)
    c1 = capa(a1, [0, 4], [6, 5], [CIAN, VERDE], ["x\n(n = 6)", "y\n(m = 5)"],
              "W x:  m · n = 30 MACs")
    c2 = capa(a2, [0, 2, 4], [6, 2, 5], [CIAN, NARANJA, VERDE], ["x\n(n = 6)", "V x\n(r = 2)", "y\n(m = 5)"],
              "U (V x):  r · (m + n) = 22 MACs")
    assert (c1, c2) == (30, 22)
    guardar(fig, "factorizacion-dos_capas.png")


def figura_svd_diagrama():
    """W = U Σ Vᵀ (8×6), con lo que se conserva al truncar a k = 2 en color."""
    k, m, n = 2, 8, 6
    p = min(m, n)
    tenue = 0.18
    fig, ax = plt.subplots(figsize=(11, 3.8), facecolor=BG)
    lienzo(ax)
    matriz(ax, 0, 8, m, n, CIAN)
    texto(ax, 3, -0.9, "W  (m × n)", CIAN, 14)
    texto(ax, 6.9, 4, "=", FG, 28)
    matriz(ax, 8, 8, m, p, VERDE, alfa=[[0.75 if j < k else tenue for j in range(p)] for _ in range(m)])
    texto(ax, 11, -0.9, "U  (m × p)", VERDE, 14)
    sigma = np.linspace(1, 0.25, p)
    alfa_s = [[(0.9 * sigma[i] if i < k else tenue) if i == j else 0.0 for j in range(p)] for i in range(p)]
    matriz(ax, 15, 7, p, p, ROSA, alfa=alfa_s)
    for i in range(p):
        texto(ax, 15.5 + i, 6.5 - i, f"σ{chr(0x2081 + i)}", FG if i < k else "#8890a8", 10)
    texto(ax, 18, -0.9, "Σ  (p × p)", ROSA, 14)
    matriz(ax, 22, 7, p, n, NARANJA, alfa=[[0.75 if i < k else tenue for _ in range(n)] for i in range(p)])
    texto(ax, 25, -0.9, "Vᵀ  (p × n)", NARANJA, 14)
    texto(ax, 21.5, 4, "·", FG, 26)
    texto(ax, 14.5, 4, "·", FG, 26)
    texto(ax, 17.5, -2.1, "p = mín(m, n).  En color, lo que se conserva al truncar a k = 2:  "
          "Uₖ Σₖ  (m × k)  y  Vₖᵀ  (k × n)", FG, 12)
    ax.set_xlim(-0.5, 28.5)
    ax.set_ylim(-2.7, 8.4)
    guardar(fig, "factorizacion-svd_diagrama.png")


def figura_svd_k():
    """Una matriz de 96 × 96 truncada a k: U_k (96 × k) y V_kᵀ (k × 96), a escala."""
    m = n = 96
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), facecolor=BG)
    esc = 0.06
    for ax, k in zip(axes, [2, 8, 24, 48]):
        lienzo(ax)
        alto, ancho = m * esc, k * esc
        ax.add_patch(Rectangle((0, -alto), ancho, alto, facecolor=VERDE, alpha=0.7, edgecolor=VERDE))
        ax.add_patch(Rectangle((ancho + 0.45, -k * esc), n * esc, k * esc, facecolor=NARANJA, alpha=0.7,
                               edgecolor=NARANJA))
        ax.add_patch(Rectangle((ancho + 0.45, -alto), n * esc, alto, fill=False, edgecolor=GRID,
                               linestyle="--", linewidth=1))
        texto(ax, ancho + 0.2, -0.25, "·", FG, 16)
        valores = k * (m + n)
        pie = f"k = {k}\n{k} · (96 + 96) = {miles(valores)}\n{valores / (m * n):.0%} de 9 216".replace("%", " %")
        if k == 48:
            pie += " (el límite)"
        texto(ax, (ancho + 0.45 + n * esc) / 2, -alto - 1.2, pie, FG, 11)
        ax.set_xlim(-0.2, 9.4)
        ax.set_ylim(-alto - 2.2, 0.4)
    guardar(fig, "factorizacion-svd_k.png")


def foto_centrada():
    X = np.asarray(Image.open(FOTO).convert("L"), dtype=float) / 255
    media = X.mean()
    U, S, Vt = np.linalg.svd(X - media, full_matrices=False)
    return X, media, U, S, Vt


def figura_svd_energia():
    """Valores singulares de la foto (sin el brillo medio) y energía acumulada vs. k."""
    _, _, _, S, _ = foto_centrada()
    k = np.arange(1, len(S) + 1)
    acumulada = np.cumsum(S ** 2) / np.sum(S ** 2) * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9), facecolor=BG)
    a1.bar(k, S, color=VIOLETA, width=0.8)
    ejes(a1, "Índice i", "σᵢ")
    a1.set_title("Valores singulares, de mayor a menor", color=FG, fontsize=12)
    a2.plot(k, acumulada, color=VERDE, linewidth=2.5)
    for kk in K_FOTO:
        a2.scatter([kk], [acumulada[kk - 1]], color=NARANJA, s=50, zorder=3)
        a2.annotate(f"k = {kk}: {acumulada[kk - 1]:.0f} %", (kk, acumulada[kk - 1]), textcoords="offset points",
                    xytext=(10, -14), color=NARANJA, fontsize=11)
    a2.axvline(48, color=ROSA, linestyle=":", linewidth=1.5)
    a2.text(49.5, 45, "límite (k = 48)", color=ROSA, fontsize=10)
    ejes(a2, "k (valores singulares que se conservan)", "Energía acumulada (%)")
    a2.set_title("Energía (Σσ²) de los k más grandes", color=FG, fontsize=12)
    guardar(fig, "factorizacion-svd_energia.png")


def figura_svd_imagen():
    """La foto en grises: el brillo medio más la aproximación de rango k."""
    X, media, U, S, Vt = foto_centrada()
    m, n = X.shape
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), facecolor=BG)
    for ax, k in zip(axes, K_FOTO + [min(m, n)]):
        Xk = media + (U[:, :k] * S[:k]) @ Vt[:k, :]
        ax.imshow(np.clip(Xk, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        if k == min(m, n):
            titulo = f"Original ({m}×{n})\n{miles(m * n)} valores"
        else:
            titulo = f"Rango {k}\nguarda el {k * (m + n) / (m * n):.0%} de los valores".replace("%", " %")
        ax.set_title(titulo, color=FG, fontsize=11)
    guardar(fig, "factorizacion-svd_imagen.png")


def cubo(ax, x, y, ancho, alto, prof, color, alfa=0.55):
    """Prisma en proyección oblicua: frente ancho × alto en (x, y) (esquina inferior izquierda), fondo `prof`."""
    dx, dy = 0.5 * prof, 0.4 * prof
    caras = [
        [(x, y), (x + ancho, y), (x + ancho, y + alto), (x, y + alto)],
        [(x, y + alto), (x + ancho, y + alto), (x + ancho + dx, y + alto + dy), (x + dx, y + alto + dy)],
        [(x + ancho, y), (x + ancho + dx, y + dy), (x + ancho + dx, y + alto + dy), (x + ancho, y + alto)],
    ]
    for c, a in zip(caras, (alfa, alfa * 0.75, alfa * 0.5)):
        ax.add_patch(plt.Polygon(c, closed=True, facecolor=color, alpha=a, edgecolor=color, linewidth=1.5))


def figura_tucker():
    """Tucker de un tensor de 3 dimensiones: núcleo G chico y una matriz por dimensión."""
    fig, ax = plt.subplots(figsize=(11, 4.2), facecolor=BG)
    lienzo(ax)
    cubo(ax, 0, 0, 4, 4, 4, CIAN)
    texto(ax, 2, -0.8, "W  (I × J × K)", CIAN, 14)
    texto(ax, 7.2, 2.4, "≈", FG, 30)
    # U(1): I × R1 a la izquierda del núcleo
    ax.add_patch(Rectangle((8.6, 0), 1.6, 4, facecolor=VERDE, alpha=0.6, edgecolor=VERDE, linewidth=1.5))
    texto(ax, 9.4, -0.8, "U⁽¹⁾  (I × R₁)", VERDE, 13)
    # núcleo G: R1 × R2 × R3
    cubo(ax, 11.0, 1.2, 1.6, 1.6, 1.6, ROSA, alfa=0.8)
    texto(ax, 12.2, 0.4, "G  (R₁ × R₂ × R₃)", ROSA, 13)
    # U(2): R2 × J a la derecha
    ax.add_patch(Rectangle((14.0, 1.2), 4, 1.6, facecolor=NARANJA, alpha=0.6, edgecolor=NARANJA, linewidth=1.5))
    texto(ax, 16.0, 0.4, "U⁽²⁾  (J × R₂)", NARANJA, 13)
    # U(3): K × R3 hacia el fondo, arriba del núcleo
    x0, y0, prof = 11.0, 3.8, 4
    dx, dy = 0.5 * prof, 0.4 * prof
    ax.add_patch(plt.Polygon([(x0, y0), (x0 + 1.6, y0), (x0 + 1.6 + dx, y0 + dy), (x0 + dx, y0 + dy)], closed=True,
                             facecolor=VIOLETA, alpha=0.6, edgecolor=VIOLETA, linewidth=1.5))
    texto(ax, x0 + 4.6, y0 + 1.0, "U⁽³⁾  (K × R₃)", VIOLETA, 13)
    ax.set_xlim(-0.5, 19.5)
    ax.set_ylim(-1.4, 6.2)
    guardar(fig, "factorizacion-tucker.png")


def figura_kernel4d():
    """El kernel de una conv: C_out filtros × C_in canales de k × k."""
    c_out, c_in, k = 4, 3, 3
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7, 5.2), facecolor=BG)
    lienzo(ax)
    paso = k + 1
    for o in range(c_out):
        for i in range(c_in):
            matriz(ax, i * paso, -o * paso, k, k, CIAN, alfa=rng.uniform(0.15, 0.9, (k, k)))
    texto(ax, (c_in * paso - 1) / 2, 1.0, f"Cᵢₙ = {c_in} canales de entrada", CIAN, 13)
    texto(ax, -1.2, -(c_out * paso - 1) / 2, f"Cₒᵤₜ = {c_out} filtros", VERDE, 13, rotation=90)
    texto(ax, c_in * paso + 0.4, -1.5, f"← k × k = {k} × {k}", NARANJA, 12, ha="left")
    texto(ax, (c_in * paso - 1) / 2, -c_out * paso - 0.3,
          f"{c_out} · {c_in} · {k} · {k} = {c_out * c_in * k * k} pesos", FG, 13)
    ax.set_xlim(-2, c_in * paso + 4.5)
    ax.set_ylim(-c_out * paso - 1, 1.7)
    guardar(fig, "factorizacion-kernel4d.png")


def celdas(ax, x, y, valores):
    """Matriz chica con el valor escrito en cada celda; color según el signo."""
    valores = np.atleast_2d(valores)
    for i, fila in enumerate(valores):
        for j, v in enumerate(fila):
            c = VERDE if v > 0 else ROSA if v < 0 else GRID
            ax.add_patch(Rectangle((x + j, y - i - 1), 1, 1, facecolor=c, alpha=0.35 if v else 0.6,
                                   edgecolor=FG, linewidth=1))
            texto(ax, x + j + 0.5, y - i - 0.5, f"{v:g}".replace("-", "−"), FG, 15)


def figura_espacial():
    """Sobel 3×3 = [1 2 1]ᵀ · [1 0 −1]: un kernel de rango 1."""
    col = np.array([[1], [2], [1]])
    fila = np.array([[1, 0, -1]])
    fig, ax = plt.subplots(figsize=(9, 3.4), facecolor=BG)
    lienzo(ax)
    celdas(ax, 0, 3, col @ fila)
    texto(ax, 1.5, -0.6, "3 × 3: 9 MACs por píxel", CIAN, 12)
    texto(ax, 4, 1.5, "=", FG, 26)
    celdas(ax, 5, 3, col)
    texto(ax, 5.5, -0.6, "3 × 1", NARANJA, 12)
    texto(ax, 7, 1.5, "·", FG, 26)
    celdas(ax, 8, 2, fila)
    texto(ax, 9.5, 0.3, "1 × 3", NARANJA, 12)
    texto(ax, 9.5, -0.6, "3 + 3 = 6 MACs por píxel", NARANJA, 12)
    ax.set_xlim(-0.5, 12.5)
    ax.set_ylim(-1.1, 3.4)
    guardar(fig, "factorizacion-espacial.png")


def figura_espectro(res):
    """Energía acumulada de fc1 (784→64): pesos iniciales vs. entrenados."""
    r, limite = 16, res["rango_limite"]["fc1"]
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=BG)
    for clave, etiqueta, color in (("entrenada", "Pesos entrenados", VERDE),
                                   ("inicial", "Pesos iniciales (aleatorios)", CIAN)):
        S = np.array(res["espectro"][clave])
        acumulada = np.cumsum(S ** 2) / np.sum(S ** 2)
        k = np.arange(1, len(S) + 1)
        ax.plot(k, acumulada * 100, color=color, linewidth=2.5, label=etiqueta)
        ax.annotate(f"{acumulada[r - 1]:.0%}".replace("%", " %"), (r, acumulada[r - 1] * 100),
                    textcoords="offset points", xytext=(8, -14), color=color, fontsize=11)
    ax.axvline(r, color=NARANJA, linestyle="--", linewidth=1.5, label=f"r = {r}")
    ax.axvline(limite, color=ROSA, linestyle=":", linewidth=1.5, label=f"Rango límite ≈ {limite:.0f}")
    ejes(ax, "Cantidad de valores singulares que se conservan (k)", "Energía acumulada (%)")
    ax.set_title("fc1, Linear(784→64): energía (Σσ²) de los k más grandes", color=FG, fontsize=12)
    leyenda(ax, loc="lower right")
    guardar(fig, "factorizacion-espectro.png")


def figura_svd_mlp(res):
    """Accuracy vs. rango y MACs/parámetros como % del baseline."""
    rangos = sorted(int(r) for r in res["rangos"])
    d = [res["rangos"][str(r)] for r in rangos]
    base = res["baseline"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=BG)

    a1.axhline(base["acc_ft"] * 100, color=CIAN, linestyle="--", linewidth=1.5,
               label=f"Baseline + FT ({base['acc_ft']:.1%})".replace("%", " %"))
    a1.plot(rangos, [x["acc_sin_ft"] * 100 for x in d], "o--", color=NARANJA, linewidth=2, label="SVD sin FT")
    a1.plot(rangos, [x["acc_ft"] * 100 for x in d], "s-", color=VERDE, linewidth=2.5, label="SVD con FT")
    ejes(a1, "Rango r", "Accuracy (%)")
    a1.set_xticks(rangos)
    a1.set_title("Accuracy", color=FG, fontsize=12)
    leyenda(a1, loc="lower right")

    x = np.arange(len(rangos))
    macs = [v["macs"] / base["macs"] * 100 for v in d]
    params = [v["params"] / base["params"] * 100 for v in d]
    a2.bar(x - 0.2, macs, 0.4, color=VIOLETA, label="MACs")
    a2.bar(x + 0.2, params, 0.4, color=ROSA, label="Parámetros")
    for xi, v in zip(x, macs):
        a2.text(xi - 0.2, v + 1.5, f"{v:.0f} %", color=FG, ha="center", fontsize=9)
    ejes(a2, "Rango r", "% del baseline")
    a2.set_xticks(x, [str(r) for r in rangos])
    a2.set_ylim(0, 100)
    a2.set_title("MACs y parámetros (dos capas)", color=FG, fontsize=12)
    leyenda(a2, loc="upper left")
    guardar(fig, "factorizacion-svd_mlp.png")


def figura_convs(res):
    """Accuracy vs. MACs de cada variante de las convoluciones."""
    colores = {"—": CIAN, "después de entrenar": NARANJA, "diseño": VERDE}
    etiquetas = {"—": "Estándar", "después de entrenar": "Tucker-2: después de entrenar",
                 "diseño": "Al diseñar"}
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=BG)
    vistos = set()
    for m in res["modelos"]:
        c = m["cuando"]
        ax.scatter(m["macs"] / 1e6, m["acc"] * 100, color=colores[c], s=70, zorder=3,
                   label=None if c in vistos else etiquetas[c])
        vistos.add(c)
        ax.annotate(m["nombre"].replace("%)", " %)"), (m["macs"] / 1e6, m["acc"] * 100), textcoords="offset points",
                    xytext=(7, 5), color=FG, fontsize=9)
    ejes(ax, "MACs (millones)", "Accuracy (%)")
    ax.set_xlim(0, 2.25)
    ax.set_title("Convoluciones: accuracy vs. MACs", color=FG, fontsize=12)
    leyenda(ax, loc="lower right")
    guardar(fig, "factorizacion-convs.png")


def main():
    svd = json.loads((SALIDAS / "svd_resultados.json").read_text())
    convs = json.loads((SALIDAS / "convs_resultados.json").read_text())
    figura_rango_bajo()
    figura_dos_capas()
    figura_svd_diagrama()
    figura_svd_k()
    figura_svd_energia()
    figura_svd_imagen()
    figura_kernel4d()
    figura_tucker()
    figura_espacial()
    figura_espectro(svd)
    figura_svd_mlp(svd)
    figura_convs(convs)


if __name__ == "__main__":
    main()
