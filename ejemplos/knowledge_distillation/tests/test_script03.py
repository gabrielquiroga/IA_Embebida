"""Tests de script03.py (KD por activaciones).

Uso:
    cd examples/knowledge_distillation
    uv run --with pytest python -m pytest tests -q
"""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import script03
from kd_utils import CNNChica, CNNProfesor, entrenar
from script03 import VARIANTES, Proyector, entrenar_variante, paso_variante


def _profesor():
    return CNNProfesor().eval().requires_grad_(False)


def test_proyector_forma():
    out = Proyector(16, 64)(torch.randn(3, 16, 14, 14))
    assert out.shape == (3, 64, 14, 14)


def test_proyector_se_entrena():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(8, 1, 28, 28, generator=g)
    y = torch.arange(8) % 10
    train = DataLoader(TensorDataset(X, y, torch.arange(8)), batch_size=4)
    test = DataLoader(TensorDataset(X, y), batch_size=4)
    alumno, profesor, proyector = CNNChica(), _profesor(), Proyector(16, 64)
    antes = next(proyector.parameters()).detach().clone()

    entrenar(alumno, train, test, 1, 1e-2, paso_variante("activaciones", alumno, profesor, proyector),
             extra=list(proyector.parameters()))

    despues = next(proyector.parameters())
    assert not torch.allclose(antes, despues)


def test_parecido_de_un_modelo_consigo_mismo_es_uno():
    torch.manual_seed(0)
    a, b = CNNChica().eval(), CNNChica().eval()
    X, y = torch.randn(8, 1, 28, 28), torch.zeros(8, dtype=torch.long)
    test = DataLoader(TensorDataset(X, y), batch_size=4)
    assert script03.parecido(a, a, test) == pytest.approx(1.0, abs=1e-5)
    assert script03.parecido(a, b, test) < 0.999


@pytest.mark.parametrize("nombre", VARIANTES)
def test_el_profesor_no_recibe_gradiente(nombre):
    torch.manual_seed(0)
    profesor = CNNProfesor().eval()  # sin congelar: es el paso el que no le tiene que calcular gradiente
    alumno = CNNChica()
    proyector = Proyector(16, 64) if nombre in script03.USAN_ACTIVACIONES else None
    X, y = torch.randn(4, 1, 28, 28), torch.tensor([0, 1, 2, 3])
    paso_variante(nombre, alumno, profesor, proyector)(X, y, torch.arange(4)).backward()
    assert all(p.grad is None for p in profesor.parameters())
    assert any(p.grad is not None for p in alumno.parameters())


def test_variantes_sin_proyector():
    X = torch.randn(4, 1, 28, 28)
    y = torch.tensor([0, 1, 2, 3])
    idx = torch.arange(4)
    alumno, profesor = CNNChica(), _profesor()
    for nombre in ("sin_kd", "salidas"):
        assert paso_variante(nombre, alumno, profesor, None)(X, y, idx).ndim == 0
    with pytest.raises(ValueError):
        paso_variante("activaciones", alumno, profesor, None)
    with pytest.raises(ValueError):
        paso_variante("salidas_activaciones", alumno, profesor, None)


def test_variantes_mismo_inicio_y_mismo_orden(monkeypatch):
    """Con la misma semilla, las cuatro variantes parten del mismo alumno y ven los batches en el mismo orden."""
    X, y = torch.randn(64, 1, 28, 28), torch.arange(64) % 10
    train = DataLoader(TensorDataset(X, y, torch.arange(64)), batch_size=8, shuffle=True)
    vistos = {}

    def entrenar_falso(alumno, train_loader, *args, **kwargs):
        pesos = {k: v.clone() for k, v in alumno.state_dict().items()}
        orden = torch.cat([idx for _, _, idx in train_loader])
        vistos[nombre] = (pesos, orden)
        return [0.0]

    monkeypatch.setattr(script03, "entrenar", entrenar_falso)
    monkeypatch.setattr(script03, "parecido", lambda *a: 0.0)
    for nombre in VARIANTES:
        entrenar_variante(nombre, 0, _profesor(), train, None, 64)

    pesos_ref, orden_ref = vistos["sin_kd"]
    for nombre in VARIANTES:
        pesos, orden = vistos[nombre]
        assert all(torch.equal(pesos[k], pesos_ref[k]) for k in pesos_ref), nombre
        assert torch.equal(orden, orden_ref), nombre
