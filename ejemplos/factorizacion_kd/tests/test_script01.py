"""Tests de script01.py (KD para recuperar un modelo comprimido con Tucker-2).

Uso:
    cd examples/factorizacion_kd
    uv run --with pytest python -m pytest tests -q
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import script01
from kd_utils import activaciones
from script01 import CAPAS, VARIANTES, CNNBase, aplicar_tucker2, fine_tuning, paso_ft, tucker2


def test_formas_iguales_tras_tucker2():
    base = CNNBase().eval()
    comprimido = aplicar_tucker2(base, 0.25).eval()
    x = torch.randn(2, 1, 28, 28)
    _, acts_b = activaciones(base, x, CAPAS)
    _, acts_c = activaciones(comprimido, x, CAPAS)
    for nombre, ab, ac in zip(CAPAS, acts_b, acts_c):
        assert ab.shape == ac.shape, nombre


def test_paso_sin_etiquetas_ignora_y():
    torch.manual_seed(0)
    profesor = CNNBase().eval().requires_grad_(False)
    alumno = aplicar_tucker2(profesor, 0.25).eval()
    paso = paso_ft("sin_etiquetas", alumno, profesor)
    X = torch.randn(8, 1, 28, 28)
    y = torch.randint(0, 10, (8,))
    idx = torch.arange(8)
    a = paso(X, y, idx)
    b = paso(X, y[torch.randperm(8)], idx)
    assert torch.allclose(a, b)


@pytest.mark.parametrize("nombre", ["etiquetas", "salidas", "salidas_activaciones"])
def test_paso_con_etiquetas_usa_y(nombre):
    # Control de test_paso_sin_etiquetas_ignora_y: las otras variantes sí dependen de y.
    torch.manual_seed(0)
    profesor = CNNBase().eval().requires_grad_(False)
    alumno = aplicar_tucker2(profesor, 0.25).eval()
    paso = paso_ft(nombre, alumno, profesor)
    X = torch.randn(8, 1, 28, 28)
    y = torch.randint(0, 10, (8,))
    idx = torch.arange(8)
    assert not torch.allclose(paso(X, y, idx), paso(X, (y + 1) % 10, idx))


def test_tucker2_rango_completo_es_exacto():
    conv = nn.Conv2d(8, 12, 3, padding=1)
    x = torch.randn(2, 8, 10, 10)
    assert torch.allclose(tucker2(conv, 12, 8)(x), conv(x), atol=1e-4)


@pytest.mark.parametrize("nombre", VARIANTES)
def test_fine_tuning_entrena_todo_el_alumno(nombre, monkeypatch):
    # Como en main(): el profesor queda congelado antes de comprimirlo.
    torch.manual_seed(0)
    profesor = CNNBase().eval().requires_grad_(False)
    comprimido = aplicar_tucker2(profesor, 0.25)
    pesos_profesor = [p.clone() for p in profesor.parameters()]
    pesos_comprimido = {k: v.clone() for k, v in comprimido.named_parameters()}

    X, y = torch.randn(32, 1, 28, 28), torch.randint(0, 10, (32,))
    train = DataLoader(TensorDataset(X, y, torch.arange(32)), batch_size=16, shuffle=True)
    test = DataLoader(TensorDataset(X, y), batch_size=16)

    alumnos = []
    entrenar_real = script01.entrenar

    def entrenar_y_guardar(modelo, *args, **kwargs):
        alumnos.append(modelo)
        return entrenar_real(modelo, *args, **kwargs)

    monkeypatch.setattr(script01, "entrenar", entrenar_y_guardar)
    monkeypatch.setattr(script01, "EPOCHS_FT", 1)
    curva = fine_tuning(nombre, 0, comprimido, profesor, train, test)
    assert len(curva) == 2  # época 0 (sin fine-tuning) y la única época

    (alumno,) = alumnos
    assert all(p.requires_grad for p in alumno.parameters())
    for k, p in alumno.named_parameters():
        assert not torch.equal(p, pesos_comprimido[k]), f"{k} no se entrenó"
    assert not any(p.requires_grad for p in profesor.parameters())
    assert all(torch.equal(a, b) for a, b in zip(pesos_profesor, profesor.parameters()))
