"""Tests de script01.py (KD por salidas).

Uso:
    cd examples/knowledge_distillation
    uv run --with pytest python -m pytest tests -q
"""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from kd_utils import MLP, perdida_kd
from script01 import ALPHA, T, confusiones, correlacion_fuera_diagonal, elegir_ejemplos, paso_kd


def test_paso_kd_usa_el_logit_de_cada_imagen():
    g = torch.Generator().manual_seed(0)
    alumno = MLP()
    X = torch.randn(3, 1, 28, 28, generator=g)
    y = torch.tensor([1, 2, 3])
    logits_prof = torch.randn(20, 10, generator=g) * 3
    idx = torch.tensor([5, 2, 9])

    obtenida = paso_kd(alumno, logits_prof, T, ALPHA)(X, y, idx)
    esperada = perdida_kd(alumno(X), logits_prof[idx], y, T, ALPHA)
    equivocada = perdida_kd(alumno(X), logits_prof[:3], y, T, ALPHA)

    assert torch.allclose(obtenida, esperada)
    assert not torch.allclose(obtenida, equivocada)


def test_confusiones_filas_suman_uno():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(200, 1, 28, 28, generator=g)
    y = torch.arange(200) % 10
    loader = DataLoader(TensorDataset(X, y), batch_size=64)

    c = confusiones(MLP(), loader)

    assert c.shape == (10, 10)
    assert np.allclose(c.sum(axis=1), 1.0)


def _logits_con_prob(clase, p, n_clases=10):
    """Logits tales que softmax da p en `clase` y el resto repartido igual."""
    resto = (1 - p) / (n_clases - 1)
    v = torch.full((n_clases,), float(np.log(resto)))
    v[clase] = float(np.log(p))
    return v


def test_elegir_ejemplos_filtra_camisa_y_toma_la_primera():
    y = torch.tensor([6, 6, 6, 6, 7, 7, 8, 8])
    filas = [
        _logits_con_prob(6, 0.99),  # camisa muy segura: se descarta
        _logits_con_prob(3, 0.95),  # camisa mal clasificada: se descarta
        _logits_con_prob(6, 0.7),   # primera válida
        _logits_con_prob(6, 0.6),   # válida pero no es la primera
        _logits_con_prob(0, 0.9),   # zapatilla mal clasificada
        _logits_con_prob(7, 0.99),  # primera zapatilla bien clasificada
        _logits_con_prob(8, 0.99),  # primer bolso
        _logits_con_prob(8, 0.5),
    ]
    X = torch.arange(8, dtype=torch.float32).view(8, 1, 1, 1).expand(8, 1, 28, 28) / 10 * 2 - 1
    ej = elegir_ejemplos(torch.stack(filas), X, y)

    assert [e["clase"] for e in ej] == [6, 7, 8]
    assert [e["nombre"] for e in ej] == ["Camisa", "Zapatilla", "Bolso"]
    assert ej[0]["imagen"][0][0] == pytest.approx(0.2)  # índice 2
    assert ej[1]["imagen"][0][0] == pytest.approx(0.5)  # índice 5
    assert ej[2]["imagen"][0][0] == pytest.approx(0.6)  # índice 6
    assert len(ej[0]["logits_profesor"]) == 10


def test_elegir_ejemplos_sin_candidato_da_error_claro():
    y = torch.tensor([6, 7, 8])
    logits = torch.stack([_logits_con_prob(6, 0.99), _logits_con_prob(7, 0.9), _logits_con_prob(8, 0.9)])
    X = torch.zeros(3, 1, 28, 28)
    with pytest.raises(ValueError, match="Camisa"):
        elegir_ejemplos(logits, X, y)


def test_correlacion_fuera_diagonal_ignora_la_diagonal():
    g = np.random.default_rng(0)
    a = g.random((10, 10))
    b = a.copy()
    b[np.eye(10, dtype=bool)] = g.random(10) * 100  # diagonal distinta
    assert correlacion_fuera_diagonal(a, b) == pytest.approx(1.0)
    c = a.copy()
    c[~np.eye(10, dtype=bool)] = g.random(90)  # fuera de la diagonal distinto
    assert correlacion_fuera_diagonal(a, c) < 0.9
