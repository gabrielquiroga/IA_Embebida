"""Utilidades compartidas de la sección de destilación de conocimiento (KD).

Provee datos en memoria con índices, pérdidas de KD, extracción de activaciones,
un loop de entrenamiento genérico y los modelos profesor y alumnos.
"""

import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from pytorch_utils import _DATASETS_ROOT, evaluate, set_reproducibility

_MODELS_DIR = Path(__file__).resolve().parent / "models"


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------


class _ConIndice(Dataset):
    """Devuelve (X, y, idx) con idx = posición en el train completo."""

    def __init__(self, X, y, indices):
        self.X, self.y, self.indices = X, y, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        return self.X[j], self.y[j], j


def _normalizar(data: torch.Tensor) -> torch.Tensor:
    return ((data.float() / 255 - 0.5) / 0.5).unsqueeze(1)


def datos_en_memoria(batch_size: int = 256, fraccion: float = 1.0, semilla: int = 42):
    """Fashion MNIST en memoria. Devuelve (train_loader, test_loader, X_train).

    El train loader da (X, y, idx), con idx = índice en el train completo.
    Con fraccion < 1 usa un subconjunto fijo (depende solo de la semilla).
    """
    train = datasets.FashionMNIST(_DATASETS_ROOT, train=True, download=True)
    test = datasets.FashionMNIST(_DATASETS_ROOT, train=False, download=True)
    X_train, y_train = _normalizar(train.data), train.targets
    X_test, y_test = _normalizar(test.data), test.targets

    n = len(X_train)
    if fraccion < 1.0:
        g = torch.Generator().manual_seed(semilla)
        indices = torch.randperm(n, generator=g)[: round(n * fraccion)]
    else:
        indices = torch.arange(n)

    train_loader = DataLoader(_ConIndice(X_train, y_train, indices), batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(torch.utils.data.TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader, X_train


@torch.no_grad()
def logits_de(modelo: nn.Module, X: torch.Tensor, batch: int = 1024) -> torch.Tensor:
    """Logits (N, 10) del modelo en modo eval, sin gradiente."""
    modelo.eval()
    return torch.cat([modelo(X[i : i + batch]) for i in range(0, len(X), batch)])


# ---------------------------------------------------------------------------
# Pérdidas
# ---------------------------------------------------------------------------


def perdida_kd(logits_a: torch.Tensor, logits_p: torch.Tensor, y: torch.Tensor | None, T: float, alpha: float) -> torch.Tensor:
    """(1-α)·CE(alumno, y) + α·T²·KL(profesor ‖ alumno), con ambos suavizados por T.

    Con y=None devuelve solo el término blando T²·KL (no usa alpha).
    """
    blando = T**2 * F.kl_div(
        F.log_softmax(logits_a / T, dim=1),
        F.softmax(logits_p / T, dim=1),
        reduction="batchmean",
    )
    if y is None:
        return blando
    return (1 - alpha) * F.cross_entropy(logits_a, y) + alpha * blando


def perdida_activaciones(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """MSE relativo: MSE(a, b) / mean(b²). b es la activación del profesor."""
    b = b.detach()
    return F.mse_loss(a, b) / b.pow(2).mean()


def activaciones(modelo: nn.Module, x: torch.Tensor, capas: list[str]):
    """Devuelve (logits, [salida de cada capa nombrada]) con forward hooks temporales."""
    salidas: dict[str, torch.Tensor] = {}
    hooks = [
        modelo.get_submodule(n).register_forward_hook(lambda m, i, o, n=n: salidas.__setitem__(n, o))
        for n in capas
    ]
    try:
        logits = modelo(x)
    finally:
        for h in hooks:
            h.remove()
    return logits, [salidas[n] for n in capas]


def mapa_atencion(a: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, H·W): relu(a)² promediado en canales, norma L2 = 1 por imagen."""
    m = F.relu(a).pow(2).mean(dim=1).flatten(1)
    return F.normalize(m, dim=1)


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------


def entrenar(
    modelo: nn.Module,
    train_loader,
    test_loader,
    epocas: int,
    lr: float,
    paso: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    extra: Iterable[nn.Parameter] = (),
    evaluar_inicio: bool = False,
) -> list[float]:
    """Entrena con Adam; la pérdida de cada batch la calcula paso(X, y, idx).

    Devuelve la accuracy de test después de cada época (la de la época 0 va primero
    si evaluar_inicio).
    """
    device = next(modelo.parameters()).device
    opt = torch.optim.Adam(list(modelo.parameters()) + list(extra), lr=lr)
    accs = [evaluate(modelo, test_loader, device)] if evaluar_inicio else []
    for ep in range(1, epocas + 1):
        t0 = time.time()
        modelo.train()
        total, n = 0.0, 0
        for X, y, idx in train_loader:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            loss = paso(X, y, idx)
            loss.backward()
            opt.step()
            total += loss.item() * len(X)
            n += len(X)
        accs.append(evaluate(modelo, test_loader, device))
        print(f"  época {ep:2d}/{epocas}  loss {total / n:.4f}  acc {accs[-1]:.4f}  ({time.time() - t0:.1f} s)")
    return accs


def media_desvio(valores: list[float]) -> tuple[float, float]:
    """Media y desvío muestral (ddof=1); con un solo valor, el desvío es 0."""
    v = np.asarray(valores, dtype=float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------


class CNNProfesor(nn.Module):
    """3 convs (32, 64, 128) + 2 lineales, con dropout 0.3 antes de la salida. 28 -> 14 -> 7 -> 3."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc1 = nn.Linear(128 * 3 * 3, 128)
        self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        return self.fc2(self.drop(F.relu(self.fc1(x.flatten(1)))))


class CNNChica(nn.Module):
    """3 convs (8, 16, 32) + 1 lineal. Misma geometría que CNNProfesor."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.conv3 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc = nn.Linear(32 * 3 * 3, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        return self.fc(x.flatten(1))


class MLP(nn.Module):
    """MLP del curso: 784 -> 64 -> 32 -> 16 -> 10."""

    def __init__(self):
        super().__init__()
        self.red = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 10),
        )

    def forward(self, x):
        return self.red(x)


def obtener_profesor(train_loader, test_loader, epocas: int, lr: float) -> CNNProfesor:
    """Carga models/profesor.pth si existe y es de esta arquitectura; si no, lo entrena con CE y lo guarda.

    El modelo devuelto lleva `info` = {"cargado": bool, "tiempo_entrenar_s": float}.
    Al entrenar, el tiempo y la arquitectura (str del modelo) se guardan en models/profesor.json.
    Un checkpoint sin ese archivo, o de otra arquitectura (por ejemplo, de antes de agregar el
    Dropout, que no tiene parámetros y cargaría sin error), se vuelve a entrenar.

    La semilla 42 se fija antes de crear el modelo: los pesos iniciales y el orden de los
    batches son siempre los mismos, así que cargar el checkpoint da lo mismo que entrenarlo.
    """
    camino = _MODELS_DIR / "profesor.pth"
    lateral = _MODELS_DIR / "profesor.json"
    set_reproducibility(42)
    profesor = CNNProfesor()
    meta = json.loads(lateral.read_text()) if lateral.exists() else {}
    if camino.exists() and meta.get("arquitectura") == str(profesor):
        profesor.load_state_dict(torch.load(camino, map_location="cpu"))
        tiempo = meta["tiempo_entrenar_s"]
        print(f"Profesor cargado de {camino} (no se vuelve a entrenar)")
        cargado = True
    else:
        if camino.exists():
            print(f"{camino} es de otra arquitectura (o no tiene {lateral.name}): se vuelve a entrenar")
        print("Entrenando el profesor...")
        t0 = time.time()
        entrenar(profesor, train_loader, test_loader, epocas, lr, lambda X, y, idx: F.cross_entropy(profesor(X), y))
        tiempo = time.time() - t0
        _MODELS_DIR.mkdir(exist_ok=True)
        torch.save(profesor.state_dict(), camino)
        lateral.write_text(json.dumps({"tiempo_entrenar_s": tiempo, "arquitectura": str(profesor)}))
        cargado = False
    profesor.eval().requires_grad_(False)
    profesor.info = {"cargado": cargado, "tiempo_entrenar_s": tiempo}
    return profesor
