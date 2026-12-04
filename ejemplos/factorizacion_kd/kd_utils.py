"""Utilidades de KD para el ejemplo de factorización + KD (copia reducida de las de la sección de KD).

Provee datos en memoria con índices, las pérdidas de KD (salidas y activaciones), la
extracción de activaciones con hooks y un loop de entrenamiento genérico.
"""

import time
from collections.abc import Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from pytorch_utils import _DATASETS_ROOT, evaluate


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
