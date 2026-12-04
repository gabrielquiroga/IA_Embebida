"""Tests de kd_utils.py (copia reducida de la de la sección de KD).

Uso:
    cd examples/factorizacion_kd
    uv run --with pytest python -m pytest tests -q
"""

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from kd_utils import activaciones, datos_en_memoria, entrenar, media_desvio, perdida_activaciones, perdida_kd
from pytorch_utils import _DATASETS_ROOT
from script01 import CNNBase


def _logits(seed=0, n=32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 10, generator=g), torch.randn(n, 10, generator=g), torch.randint(0, 10, (n,), generator=g)


def test_perdida_kd_alpha_cero_es_ce():
    la, lp, y = _logits()
    assert torch.allclose(perdida_kd(la, lp, y, T=4.0, alpha=0.0), F.cross_entropy(la, y))


def test_perdida_kd_cero_si_iguales():
    la, _, y = _logits()
    assert perdida_kd(la, la.clone(), y, T=4.0, alpha=1.0).abs() < 1e-6


def test_perdida_kd_sin_etiquetas():
    la, lp, y = _logits()
    assert torch.allclose(perdida_kd(la, lp, None, T=4.0, alpha=0.3), perdida_kd(la, lp, y, T=4.0, alpha=1.0))


def test_perdida_activaciones():
    a, b = torch.randn(4, 8, 5, 5), torch.randn(4, 8, 5, 5)
    assert perdida_activaciones(b, b) == 0
    assert torch.allclose(perdida_activaciones(2 * a, 2 * b), perdida_activaciones(a, b), atol=1e-6)


def test_activaciones_formas_y_sin_hooks_colgados():
    m = CNNBase()
    logits, acts = activaciones(m, torch.randn(3, 1, 28, 28), ["conv1", "conv2", "conv3"])
    assert logits.shape == (3, 10)
    assert [a.shape[1] for a in acts] == [16, 32, 64]
    assert all(len(getattr(m, n)._forward_hooks) == 0 for n in ("conv1", "conv2", "conv3"))


def test_entrenar_con_evaluacion_inicial():
    torch.manual_seed(0)
    X, y = torch.randn(32, 1, 28, 28), torch.randint(0, 10, (32,))
    train = DataLoader(TensorDataset(X, y, torch.arange(32)), batch_size=16)
    test = DataLoader(TensorDataset(X, y), batch_size=16)
    m = CNNBase()
    accs = entrenar(m, train, test, 2, 1e-3, lambda X, y, idx: F.cross_entropy(m(X), y), evaluar_inicio=True)
    assert len(accs) == 3


def test_media_desvio():
    assert media_desvio([1, 2, 3]) == (2.0, 1.0)
    assert media_desvio([0.5]) == (0.5, 0.0)


@pytest.mark.skipif(not (_DATASETS_ROOT / "FashionMNIST").exists(), reason="falta Fashion MNIST")
def test_indices_alineados():
    train, _, X_train = datos_en_memoria(batch_size=64)
    X, y, idx = next(iter(train))
    assert torch.equal(X, X_train[idx])
