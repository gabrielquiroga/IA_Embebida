"""
Sección 12 — Knowledge Distillation: KD por salidas en CIFAR-100 (Avanzado, muy lento en CPU)
==============================================================================================
Un modelo grande achicado mucho: el profesor es una ResNet-18 (11.2 M de parámetros, 555 M MACs) y
los alumnos, cuatro redes de 30 k a 280 k parámetros. Cada alumno se entrena de cinco formas:

  ce_todos      CE con las 50 000 imágenes de entrenamiento
  ce_pocos      CE con 5 000 (50 por clase, siempre las mismas)
  kd_pocos      KD con esas mismas 5 000 (T = 4, α = 0.9)
  kd_todos_t4   KD con las 50 000 (T = 4, α = 0.9)
  kd_todos_t2   KD con las 50 000 (T = 2, α = 0.5)

Todas hacen el mismo número de pasos (60 épocas de las 50 000 imágenes; con 5 000, 600 épocas), con
SGD, LR coseno y augmentation (recorte con padding 4 y espejado). En KD el profesor ve exactamente la
misma imagen aumentada que el alumno. Tres semillas por variante.

T y α: los de KD con pocos datos son los habituales en CIFAR-100; con todos los datos, T = 4 y α = 0.9
le hacen perder accuracy a los tres alumnos más chicos, y T = 2, α = 0.5 fue la mejor de las que probamos.
Valen para este caso: con otro problema, otro alumno u otros datos pueden ser otras.

Tiempos: con una GPU, unas 2 h y media corriendo tres procesos a la vez (el profesor ~40 min, en
paralelo con las corridas de CE; cada corrida de alumno, de 1.5 a 11 min); en serie, más. En CPU,
días: el profesor solo pasa del día, y cada corrida de KD tarda horas porque el profesor procesa
cada batch. Para no esperar, los modelos ya entrenados están en entrenados/ (el profesor y
la semilla 0 de cada alumno y variante), y los resultados de las tres semillas en
outputs/kd_cifar100.json, que es de donde salen las figuras (kd_figuras.py).

Uso:
    cd examples/knowledge_distillation
    uv run python script02.py --evaluar      # accuracy de los modelos de entrenados/ (minutos en CPU)
    uv run python script02.py                # todo: profesor (si falta), 60 corridas y resumen
    uv run python script02.py --profesor     # solo el profesor
    uv run python script02.py --alumno resnet8 --variante kd_pocos --semilla 0   # una corrida
    uv run python script02.py --juntar       # resumen; outputs/kd_cifar100.json si están todas
    uv run python script02.py --alumno cnn_16_32_64 --variante kd_pocos --epocas 1   # probar el código

Cada corrida deja su JSON en outputs/kd_cifar100/ y, si ya está, la saltea: se puede cortar y
retomar, y correr varias a la vez en procesos distintos. --juntar pisa outputs/kd_cifar100.json (el
que viene con el repositorio) solo cuando están todas las corridas; si no, deja juntado.json en el
directorio de las corridas. Con --epocas o --epocas_profesor distintos (para probar el código rápido)
todo va a outputs/kd_cifar100_prueba_e<épocas>_p<épocas del profesor>/ y no se toca entrenados/. Una
corrida de verdad de la semilla 0 sí reemplaza el modelo de entrenados/.
"""

import argparse
import io
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from kd_utils import perdida_kd
from pytorch_utils import count_macs

AQUI = Path(__file__).resolve().parent
DATASETS = AQUI.parent / "datasets"
ENTRENADOS = AQUI / "entrenados"
CORRIDAS = AQUI / "outputs" / "kd_cifar100"
JSON_FINAL = AQUI / "outputs" / "kd_cifar100.json"
HF_URL = "https://huggingface.co/api/datasets/uoft-cs/cifar100/parquet/cifar100/{split}/0.parquet"

MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)
N_TODOS = 50_000
N_POCOS = 5_000
BATCH = 128
EPOCAS = 60
EPOCAS_PROFESOR = 200
LR = 0.05
LR_PROFESOR = 0.1
SEMILLA_PROFESOR = 42
SEMILLAS = [0, 1, 2]
SEMILLA_GUARDADA = 0

ALUMNOS = ["resnet20", "resnet8", "cnn_32_64_128", "cnn_16_32_64"]
VARIANTES = {
    "ce_todos": {"pocos": False, "T": None, "alpha": None},
    "ce_pocos": {"pocos": True, "T": None, "alpha": None},
    "kd_pocos": {"pocos": True, "T": 4.0, "alpha": 0.9},
    "kd_todos_t4": {"pocos": False, "T": 4.0, "alpha": 0.9},
    "kd_todos_t2": {"pocos": False, "T": 2.0, "alpha": 0.5},
}


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------

class Bloque(nn.Module):
    """Bloque residual básico: dos convs 3×3 con BN; atajo 1×1 si cambia el tamaño."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.atajo = nn.Identity()
        if stride != 1 or cin != cout:
            self.atajo = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(h)) + self.atajo(x))


class ResNet(nn.Module):
    """ResNet para 32×32: stem 3×3 sin pooling, etapas con stride 2 salvo la primera, GAP y lineal."""

    def __init__(self, bloques, anchos, n_clases=100):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, anchos[0], 3, 1, 1, bias=False), nn.BatchNorm2d(anchos[0]), nn.ReLU())
        capas, cin = [], anchos[0]
        for i, (n, w) in enumerate(zip(bloques, anchos)):
            for j in range(n):
                capas.append(Bloque(cin, w, 2 if (i > 0 and j == 0) else 1))
                cin = w
        self.etapas = nn.Sequential(*capas)
        self.fc = nn.Linear(cin, n_clases)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(self.etapas(self.stem(x)), 1).flatten(1))


class CNN(nn.Module):
    """Tres convs 3×3 (BN, ReLU y max pool después de cada una), GAP y lineal."""

    def __init__(self, c1, c2, c3, n_clases=100):
        super().__init__()
        capas, cin = [], 3
        for c in (c1, c2, c3):
            capas += [nn.Conv2d(cin, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
            cin = c
        self.f = nn.Sequential(*capas)
        self.fc = nn.Linear(c3, n_clases)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(self.f(x), 1).flatten(1))


MODELOS = {
    "resnet18": lambda: ResNet((2, 2, 2, 2), (64, 128, 256, 512)),
    "resnet20": lambda: ResNet((3, 3, 3), (16, 32, 64)),
    "resnet8": lambda: ResNet((1, 1, 1), (16, 32, 64)),
    "cnn_32_64_128": lambda: CNN(32, 64, 128),
    "cnn_16_32_64": lambda: CNN(16, 32, 64),
}


# ---------------------------------------------------------------------------
# Datos y augmentation (todo en memoria, en el dispositivo)
# ---------------------------------------------------------------------------

def descargar_cifar100(root=DATASETS):
    """Baja CIFAR-100 del mirror de Hugging Face (mucho más rápido que el sitio de Toronto) y lo guarda
    como cifar100.npz en examples/datasets/. Si ya está, no hace nada."""
    destino = root / "cifar100.npz"
    if destino.exists():
        return destino
    root.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for parte in ("train", "test"):
        local = root / f"cifar100_{parte}.parquet"
        if not local.exists():
            print(f"descargando CIFAR-100 {parte} ...", flush=True)
            _a_medias = local.with_name(local.name + ".part")  # si se corta, no queda un archivo roto
            try:
                urllib.request.urlretrieve(HF_URL.format(split=parte), _a_medias)
            except BaseException:
                _a_medias.unlink(missing_ok=True)
                raise
            _a_medias.replace(local)
        tabla = pq.read_table(local).to_pydict()
        col = "img" if "img" in tabla else "image"
        arrays[f"x_{parte}"] = np.stack([np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB"))
                                         for d in tabla[col]]).astype(np.uint8)
        arrays[f"y_{parte}"] = np.asarray(tabla["fine_label"], dtype=np.int64)
    a_medias = destino.with_name(destino.name + ".part")
    with open(a_medias, "wb") as f:
        np.savez(f, **arrays)
    a_medias.replace(destino)
    return destino


def cargar_cifar100(dev, train=True):
    """CIFAR-100 normalizado, como tensores en dev: (Xtr, ytr, Xte, yte), o (Xte, yte) con train=False."""
    d = np.load(descargar_cifar100())
    m = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    out = []
    for parte in (["train", "test"] if train else ["test"]):
        x = torch.from_numpy(d[f"x_{parte}"]).to(dev).permute(0, 3, 1, 2).float() / 255
        out += [((x - m) / s).contiguous(), torch.from_numpy(d[f"y_{parte}"]).to(dev)]
    return tuple(out)


def subconjunto(y, n):
    """n/100 imágenes por clase, siempre las mismas (permutación con semilla fija)."""
    k = n // 100
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(123)).to(y.device)
    yp = y[perm]
    return torch.cat([perm[yp == c][:k] for c in range(100)])


def aumentar(xb, g, pad=4):
    """Recorte aleatorio de 32×32 sobre la imagen con padding (ceros = color medio) y espejado."""
    b, dev = len(xb), xb.device
    xp = F.pad(xb, (pad, pad, pad, pad))
    oy = torch.randint(0, 2 * pad + 1, (b,), generator=g, device=dev)
    ox = torch.randint(0, 2 * pad + 1, (b,), generator=g, device=dev)
    ar = torch.arange(32, device=dev)
    filas = (oy[:, None] + ar)[:, None, :, None]
    cols = (ox[:, None] + ar)[:, None, None, :]
    out = xp[torch.arange(b, device=dev)[:, None, None, None], torch.arange(3, device=dev)[None, :, None, None],
             filas, cols]
    espejo = torch.rand(b, generator=g, device=dev) < 0.5
    return torch.where(espejo[:, None, None, None], out.flip(3), out)


def _autocast(dev):
    """bf16 en GPU; en CPU, float32 (bf16 en CPU suele ser más lento)."""
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")


@torch.no_grad()
def acc(modelo, X, y, batch=1000):
    modelo.eval()
    bien = 0
    with _autocast(X.device):
        for i in range(0, len(X), batch):
            xb = X[i:i + batch].contiguous(memory_format=torch.channels_last)
            bien += (modelo(xb).argmax(1) == y[i:i + batch]).sum().item()
    return bien / len(X)


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------

def entrenar(modelo, X, y, Xte, yte, pasos, semilla, lr, profesor=None, T=4.0, alpha=0.9, batch=BATCH,
             n_eval=30, wd=5e-4):
    """SGD con momentum y LR coseno por paso. Sin profesor: CE. Con profesor: KD sobre la misma imagen aumentada.

    Devuelve la curva [(paso, accuracy en test)], con n_eval puntos.
    """
    dev = X.device
    opt = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda p: 0.5 * (1 + math.cos(math.pi * p / pasos)))
    g = torch.Generator(device=dev).manual_seed(semilla)
    cada = max(1, pasos // n_eval)
    curva, orden, pos = [], torch.empty(0, dtype=torch.long, device=dev), 0
    modelo.train()
    for paso in range(1, pasos + 1):
        if pos + batch > len(orden):  # batches siempre llenos: se encadenan permutaciones
            orden = torch.cat([orden[pos:], torch.randperm(len(X), generator=g, device=dev)])
            pos = 0
        idx = orden[pos:pos + batch]
        pos += batch
        xb = aumentar(X[idx], g).contiguous(memory_format=torch.channels_last)
        with _autocast(dev):
            z = modelo(xb)
            if profesor is not None:
                with torch.no_grad():
                    zp = profesor(xb)
        if profesor is None:
            loss = F.cross_entropy(z.float(), y[idx])
        else:
            loss = perdida_kd(z.float(), zp.float(), y[idx], T, alpha)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if paso % cada == 0 or paso == pasos:
            curva.append((paso, acc(modelo, Xte, yte)))
            modelo.train()
    return curva


def pasos_por(epocas):
    """Pasos de `epocas` épocas sobre las 50 000 imágenes: el mismo número para todas las variantes."""
    return epocas * math.ceil(N_TODOS / BATCH)


def _params(m):
    return sum(p.numel() for p in m.parameters())


def _guardar(modelo, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu().contiguous() for k, v in modelo.state_dict().items()}, destino)


def cargar(nombre, archivo, dev):
    m = MODELOS[nombre]()
    m.load_state_dict(torch.load(archivo, map_location="cpu"))
    return m.to(dev, memory_format=torch.channels_last).eval()


def dir_corridas(corridas, epocas, epocas_profesor):
    """Con otras épocas (para probar el código), las corridas van a un directorio aparte: nunca se
    mezclan con las de verdad ni las saltean."""
    if epocas == EPOCAS and epocas_profesor == EPOCAS_PROFESOR:
        return corridas
    return corridas.with_name(f"{corridas.name}_prueba_e{epocas}_p{epocas_profesor}")


def archivo_profesor(corridas):
    """El profesor de una prueba (otras épocas) queda en su directorio; si no hay, el de entrenados/."""
    local = corridas / "profesor_resnet18.pth"
    return local if local.exists() else ENTRENADOS / "profesor_resnet18.pth"


def correr_profesor(dev, epocas, corridas, datos):
    """Entrena el profesor y lo guarda en entrenados/ (con otras épocas, en el directorio de la prueba).
    Si ya está, solo lo evalúa."""
    destino_json = corridas / "profesor.json"
    archivo = ENTRENADOS / "profesor_resnet18.pth" if epocas == EPOCAS_PROFESOR else corridas / "profesor_resnet18.pth"
    Xtr, ytr, Xte, yte = datos
    t0 = time.time()
    if archivo.exists():
        if not destino_json.exists():
            p = cargar("resnet18", archivo, dev)
            info = {"params": _params(p), "macs": count_macs(MODELOS["resnet18"](), (1, 3, 32, 32)),
                    "acc": acc(p, Xte, yte), "curva": [], "tiempo_s": None, "epocas": epocas,
                    "nota": "profesor de entrenados/, no se reentrenó"}
            corridas.mkdir(parents=True, exist_ok=True)
            destino_json.write_text(json.dumps(info))
        print(f"profesor: ya está en {archivo.relative_to(AQUI)}")
        return
    print(f"profesor resnet18: {epocas} épocas ...", flush=True)
    torch.manual_seed(SEMILLA_PROFESOR)
    p = MODELOS["resnet18"]().to(dev, memory_format=torch.channels_last)
    curva = entrenar(p, Xtr, ytr, Xte, yte, pasos_por(epocas), SEMILLA_PROFESOR, lr=LR_PROFESOR, n_eval=40)
    _guardar(p, archivo)
    info = {"params": _params(p), "macs": count_macs(MODELOS["resnet18"](), (1, 3, 32, 32)), "acc": curva[-1][1],
            "curva": curva, "tiempo_s": time.time() - t0, "epocas": epocas}
    corridas.mkdir(parents=True, exist_ok=True)
    destino_json.write_text(json.dumps(info))
    print(f"profesor resnet18: {100 * curva[-1][1]:.2f} %  [{time.time() - t0:.0f} s]", flush=True)


def correr_alumno(dev, alumno, variante, semilla, epocas, corridas, datos):
    """Una corrida: entrena el alumno con la variante y la semilla dadas y guarda su JSON."""
    destino = corridas / alumno / f"{variante}_s{semilla}.json"
    if destino.exists():
        print(f"{alumno} {variante} s{semilla}: ya está")
        return
    v = VARIANTES[variante]
    Xtr, ytr, Xte, yte = datos
    t0 = time.time()
    profesor = None
    archivo = archivo_profesor(corridas)
    if v["T"] is not None:
        if not archivo.exists():
            raise SystemExit(f"Falta el profesor ({archivo}): correr primero con --profesor")
        profesor = cargar("resnet18", archivo, dev).requires_grad_(False)
    X, y = Xtr, ytr
    if v["pocos"]:
        sub = subconjunto(ytr, N_POCOS)
        X, y = Xtr[sub].contiguous(), ytr[sub]

    torch.manual_seed(semilla)
    m = MODELOS[alumno]()
    params, macs = _params(m), count_macs(m, (1, 3, 32, 32))
    m.to(dev, memory_format=torch.channels_last)
    curva = entrenar(m, X, y, Xte, yte, pasos_por(epocas), semilla, lr=LR, profesor=profesor,
                     T=v["T"] or 1.0, alpha=v["alpha"] or 0.0)
    profesor_oficial = profesor is None or archivo == ENTRENADOS / "profesor_resnet18.pth"
    if semilla == SEMILLA_GUARDADA and epocas == EPOCAS and profesor_oficial:
        _guardar(m, ENTRENADOS / f"{alumno}_{variante}.pth")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps({"alumno": alumno, "variante": variante, "semilla": semilla, "epocas": epocas,
                                   "N": N_POCOS if v["pocos"] else N_TODOS, "T": v["T"], "alpha": v["alpha"],
                                   "params": params, "macs": macs, "acc": curva[-1][1], "curva": curva,
                                   "tiempo_s": time.time() - t0}))
    print(f"{alumno} {variante} s{semilla}: {100 * curva[-1][1]:.2f} %  [{time.time() - t0:.0f} s]", flush=True)


# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------

def faltantes(corridas):
    """Corridas que todavía no tienen JSON."""
    falta = [] if (corridas / "profesor.json").exists() else ["profesor"]
    for a in ALUMNOS:
        for v in VARIANTES:
            for s in SEMILLAS:
                if not (corridas / a / f"{v}_s{s}.json").exists():
                    falta.append(f"{a} {v} s{s}")
    return falta


def juntar(corridas):
    """Junta los JSON de cada corrida en uno solo (listas en el orden de SEMILLAS)."""
    prof = corridas / "profesor.json"
    r = {"config": {"epocas": EPOCAS, "epocas_profesor": EPOCAS_PROFESOR, "batch": BATCH, "lr": LR,
                    "lr_profesor": LR_PROFESOR, "N_todos": N_TODOS, "N_pocos": N_POCOS, "semillas": SEMILLAS,
                    "variantes": VARIANTES},
         "profesor": json.loads(prof.read_text()) if prof.exists() else None,
         "alumnos": {}}
    for a in ALUMNOS:
        al = {"params": None, "macs": None, "variantes": {}}
        for v in VARIANTES:
            d = {"semillas": [], "acc": [], "curvas": [], "tiempo_s": []}
            for s in SEMILLAS:
                f = corridas / a / f"{v}_s{s}.json"
                if f.exists():
                    c = json.loads(f.read_text())
                    al["params"], al["macs"] = c["params"], c["macs"]
                    d["semillas"].append(s)
                    d["acc"].append(c["acc"])
                    d["curvas"].append(c["curva"])
                    d["tiempo_s"].append(c["tiempo_s"])
            al["variantes"][v] = d
        r["alumnos"][a] = al
    return r


def resumen(r):
    """Tabla de texto: media ± desvío por variante y diferencia de KD contra CE con los mismos datos."""
    lineas = []
    p = r["profesor"]
    if p:
        lineas.append(f"Profesor resnet18: {100 * p['acc']:.2f} %  ({p['params']:,} parámetros, {p['macs']:,} MACs)")
    for a, al in r["alumnos"].items():
        if al["params"] is None:
            continue
        lineas.append(f"\n{a}  ({al['params']:,} parámetros, {al['macs']:,} MACs)")
        medias = {}
        for v, d in al["variantes"].items():
            if not d["acc"]:
                lineas.append(f"  {v:<13} (sin corridas)")
                continue
            acc_pc = [100 * x for x in d["acc"]]
            m = statistics.mean(acc_pc)
            s = statistics.stdev(acc_pc) if len(acc_pc) > 1 else 0.0
            medias[v] = (m, acc_pc)
            linea = f"  {v:<13} {m:6.2f} ± {s:4.2f} %  (n={len(acc_pc)})"
            base = "ce_pocos" if VARIANTES[v]["pocos"] else "ce_todos"
            if v.startswith("kd") and base in medias:
                mb, accb = medias[base]
                lado = " (todas las semillas arriba)" if min(acc_pc) > max(accb) else (
                    " (todas abajo)" if max(acc_pc) < min(accb) else "")
                linea += f"   {m - mb:+5.2f} vs {base}{lado}"
            lineas.append(linea)
    return "\n".join(lineas)


def evaluar_entrenados(dev):
    """Accuracy en test de los modelos de entrenados/ (rápido: no entrena nada)."""
    Xte, yte = cargar_cifar100(dev, train=False)
    print(f"{'modelo':<14}{'variante':<14}{'parámetros':>12}{'MACs':>14}{'accuracy':>10}")
    for nombre in ["resnet18"] + ALUMNOS:
        archivos = ([ENTRENADOS / "profesor_resnet18.pth"] if nombre == "resnet18" else
                    [ENTRENADOS / f"{nombre}_{v}.pth" for v in VARIANTES])
        for f in archivos:
            if not f.exists():
                continue
            m = cargar(nombre, f, dev)
            variante = "profesor" if nombre == "resnet18" else f.stem[len(nombre) + 1:]
            print(f"{nombre:<14}{variante:<14}{_params(m):>12,}{count_macs(MODELOS[nombre](), (1, 3, 32, 32)):>14,}"
                  f"{100 * acc(m, Xte, yte):>9.2f}%", flush=True)


def main():
    ap = argparse.ArgumentParser(description="KD por salidas en CIFAR-100 (ver el docstring).")
    ap.add_argument("--evaluar", action="store_true", help="accuracy de los modelos de entrenados/")
    ap.add_argument("--profesor", action="store_true", help="solo el profesor")
    ap.add_argument("--alumno", choices=ALUMNOS)
    ap.add_argument("--variante", choices=list(VARIANTES))
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--juntar", action="store_true",
                    help="juntar las corridas (en outputs/kd_cifar100.json solo si están todas)")
    ap.add_argument("--epocas", type=int, default=EPOCAS,
                    help="para probar el código rápido: las corridas van a un directorio aparte")
    ap.add_argument("--epocas_profesor", type=int, default=EPOCAS_PROFESOR,
                    help="para probar el código rápido: el profesor no va a entrenados/")
    ap.add_argument("--corridas", type=Path, default=CORRIDAS, help="dónde van los JSON de cada corrida")
    a = ap.parse_args()
    a.corridas = dir_corridas(a.corridas, a.epocas, a.epocas_profesor)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if a.evaluar:
        evaluar_entrenados(dev)
        return
    if a.juntar:
        _juntar_y_guardar(a.corridas)
        return

    if dev.type == "cpu":
        print("Corriendo en CPU: el profesor tarda más de un día y cada corrida de KD, horas. Los modelos ya\n"
              "entrenados están en entrenados/ (ver --evaluar) y los resultados en outputs/kd_cifar100.json.\n",
              flush=True)
    datos = cargar_cifar100(dev)
    if a.profesor:
        correr_profesor(dev, a.epocas_profesor, a.corridas, datos)
    elif a.alumno or a.variante:
        if not (a.alumno and a.variante):
            ap.error("--alumno y --variante van juntos")
        correr_alumno(dev, a.alumno, a.variante, a.semilla, a.epocas, a.corridas, datos)
    else:
        correr_profesor(dev, a.epocas_profesor, a.corridas, datos)
        for al in ALUMNOS:
            for v in VARIANTES:
                for s in SEMILLAS:
                    correr_alumno(dev, al, v, s, a.epocas, a.corridas, datos)
        _juntar_y_guardar(a.corridas)


def _juntar_y_guardar(corridas):
    """outputs/kd_cifar100.json (de donde salen las figuras) solo se pisa con todas las corridas de verdad;
    si faltan corridas o es una prueba, el resultado queda en <corridas>/juntado.json."""
    r = juntar(corridas)
    print(resumen(r))
    falta = faltantes(corridas)
    if falta:
        print(f"\nFaltan {len(falta)} corridas: " + ", ".join(falta))
    destino = JSON_FINAL if (corridas == CORRIDAS and not falta) else corridas / "juntado.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(r))
    print(f"\nGuardado: {destino.relative_to(AQUI) if destino.is_relative_to(AQUI) else destino}")


if __name__ == "__main__":
    main()
