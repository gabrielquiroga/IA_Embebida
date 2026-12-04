"""Tests de kd_utils.py.

Uso:
    cd examples/knowledge_distillation
    uv run --with pytest python -m pytest tests -q
"""

import json

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from kd_utils import (
    MLP,
    CNNChica,
    CNNProfesor,
    activaciones,
    datos_en_memoria,
    entrenar,
    logits_de,
    mapa_atencion,
    media_desvio,
    perdida_activaciones,
    perdida_kd,
)
from pytorch_utils import _DATASETS_ROOT, count_macs, count_parameters


def _logits(seed=0, n=32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 10, generator=g), torch.randn(n, 10, generator=g), torch.randint(0, 10, (n,), generator=g)


def test_perdida_kd_alpha_cero_es_ce():
    la, lp, y = _logits()
    assert torch.allclose(perdida_kd(la, lp, y, T=4.0, alpha=0.0), F.cross_entropy(la, y))


def test_perdida_kd_cero_si_iguales():
    la, _, y = _logits()
    assert perdida_kd(la, la.clone(), y, T=4.0, alpha=1.0).abs() < 1e-6


def test_perdida_kd_t2_compensa_gradiente():
    la, lp, y = _logits()

    def norma(T, dividir):
        a = la.clone().requires_grad_(True)
        p = perdida_kd(a, lp, y, T=T, alpha=1.0)
        if dividir:
            p = p / T**2
        p.backward()
        return a.grad.norm().item()

    assert 0.9 <= norma(16.0, False) / norma(8.0, False) <= 1.1
    assert 0.2 <= norma(16.0, True) / norma(8.0, True) <= 0.3


def test_perdida_kd_sin_etiquetas():
    la, lp, y = _logits()
    assert torch.allclose(perdida_kd(la, lp, None, T=4.0, alpha=0.3), perdida_kd(la, lp, y, T=4.0, alpha=1.0))


def test_perdida_activaciones():
    a, b = torch.randn(4, 8, 5, 5), torch.randn(4, 8, 5, 5)
    assert perdida_activaciones(b, b) == 0
    assert torch.allclose(perdida_activaciones(2 * a, 2 * b), perdida_activaciones(a, b), atol=1e-6)


def test_activaciones_formas():
    x = torch.randn(3, 1, 28, 28)
    logits, acts = activaciones(CNNProfesor(), x, ["conv2"])
    assert logits.shape == (3, 10) and acts[0].shape == (3, 64, 14, 14)
    _, acts = activaciones(CNNChica(), x, ["conv2"])
    assert acts[0].shape == (3, 16, 14, 14)


def test_activaciones_sin_hooks_colgados():
    m = CNNProfesor()
    activaciones(m, torch.randn(2, 1, 28, 28), ["conv2"])
    assert len(m.conv2._forward_hooks) == 0


def test_mapa_atencion():
    a = torch.randn(3, 5, 14, 14)
    m = mapa_atencion(a)
    assert m.shape == (3, 196)
    assert torch.allclose(m.norm(dim=1), torch.ones(3), atol=1e-5)
    assert torch.allclose(mapa_atencion(torch.cat([a, a], 1)), m, atol=1e-6)


def test_tamanos():
    p, c, m = CNNProfesor(), CNNChica(), MLP()
    # Los valores exactos que muestran las diapos.
    assert (count_parameters(m), count_macs(m)) == (53_018, 52_896)
    assert (count_parameters(p), count_macs(p)) == (241_546, 7_599_872)
    assert (count_parameters(c), count_macs(c)) == (8_778, 510_912)


def test_profesor_no_cambia():
    torch.manual_seed(0)
    X, y = torch.randn(64, 1, 28, 28), torch.randint(0, 10, (64,))
    loader = DataLoader(TensorDataset(X, y, torch.arange(64)), batch_size=16)
    test = DataLoader(TensorDataset(X, y), batch_size=32)
    prof = CNNProfesor().eval().requires_grad_(False)
    antes = [p.clone() for p in prof.parameters()]
    alumno = CNNChica()
    paso = lambda X, y, idx: perdida_kd(alumno(X), prof(X), y, 4.0, 0.5)
    accs = entrenar(alumno, loader, test, epocas=1, lr=1e-3, paso=paso)
    assert len(accs) == 1
    assert all(torch.equal(a, b) for a, b in zip(antes, prof.parameters()))


@pytest.mark.skipif(not (_DATASETS_ROOT / "FashionMNIST").exists(), reason="falta Fashion MNIST")
def test_indices_alineados():
    train, _, X_train = datos_en_memoria(batch_size=64)
    X, y, idx = next(iter(train))
    assert torch.equal(X, X_train[idx])
    chico, _, _ = datos_en_memoria(batch_size=64, fraccion=0.1)
    assert len(chico.dataset) == 6000


def test_logits_precalculados():
    m = CNNChica()
    X = torch.randn(20, 1, 28, 28)
    L = logits_de(m, X, batch=7)
    m.eval()
    for i in (0, 9, 19):
        assert torch.allclose(L[i], m(X[i : i + 1])[0], atol=1e-5)


def test_media_desvio():
    assert media_desvio([1, 2, 3]) == (2.0, 1.0)


def test_media_desvio_un_solo_valor():
    assert media_desvio([0.5]) == (0.5, 0.0)


def test_obtener_profesor_reentrena_si_el_checkpoint_es_de_otra_arquitectura(tmp_path, monkeypatch, capsys):
    import kd_utils

    monkeypatch.setattr(kd_utils, "_MODELS_DIR", tmp_path / "models")
    g = torch.Generator().manual_seed(0)
    X, y = torch.randn(64, 1, 28, 28, generator=g), torch.randint(0, 10, (64,), generator=g)
    loader = DataLoader(kd_utils._ConIndice(X, y, torch.arange(64)), batch_size=32)
    test = DataLoader(TensorDataset(X, y), batch_size=32)

    kd_utils.obtener_profesor(loader, test, epocas=1, lr=1e-3)
    lateral = tmp_path / "models" / "profesor.json"
    meta = json.loads(lateral.read_text())
    meta["arquitectura"] = "otra"
    lateral.write_text(json.dumps(meta))
    assert kd_utils.obtener_profesor(loader, test, epocas=1, lr=1e-3).info["cargado"] is False
    assert "otra arquitectura" in capsys.readouterr().out

    lateral.unlink()  # sin la descripción tampoco se puede saber de qué arquitectura es
    assert kd_utils.obtener_profesor(loader, test, epocas=1, lr=1e-3).info["cargado"] is False


def test_obtener_profesor_entrena_guarda_y_luego_carga(tmp_path, monkeypatch, capsys):
    import kd_utils

    monkeypatch.setattr(kd_utils, "_MODELS_DIR", tmp_path / "models")
    g = torch.Generator().manual_seed(0)
    X, y = torch.randn(64, 1, 28, 28, generator=g), torch.randint(0, 10, (64,), generator=g)
    loader = DataLoader(kd_utils._ConIndice(X, y, torch.arange(64)), batch_size=32)
    test = DataLoader(TensorDataset(X, y), batch_size=32)

    p1 = kd_utils.obtener_profesor(loader, test, epocas=1, lr=1e-3)
    assert p1.info["cargado"] is False and p1.info["tiempo_entrenar_s"] > 0
    assert (tmp_path / "models" / "profesor.pth").exists()

    p2 = kd_utils.obtener_profesor(loader, test, epocas=1, lr=1e-3)
    assert p2.info["cargado"] is True
    assert p2.info["tiempo_entrenar_s"] == pytest.approx(p1.info["tiempo_entrenar_s"])
    assert "cargado" in capsys.readouterr().out
    for a, b in zip(p1.parameters(), p2.parameters()):
        assert torch.equal(a, b)


def test_obtener_profesor_es_reproducible(tmp_path, monkeypatch):
    """Dos entrenamientos desde cero dan el mismo profesor, aunque el RNG venga en otro estado."""
    import kd_utils

    g = torch.Generator().manual_seed(0)
    X, y = torch.randn(64, 1, 28, 28, generator=g), torch.randint(0, 10, (64,), generator=g)
    loader = DataLoader(kd_utils._ConIndice(X, y, torch.arange(64)), batch_size=32, shuffle=True)
    test = DataLoader(TensorDataset(X, y), batch_size=32)

    monkeypatch.setattr(kd_utils, "_MODELS_DIR", tmp_path / "a")
    p1 = kd_utils.obtener_profesor(loader, test, epocas=1, lr=1e-3)
    torch.randn(1000)  # sorteos ajenos entre los dos entrenamientos
    monkeypatch.setattr(kd_utils, "_MODELS_DIR", tmp_path / "b")
    p2 = kd_utils.obtener_profesor(loader, test, epocas=1, lr=1e-3)

    assert p1.info["cargado"] is False and p2.info["cargado"] is False
    for a, b in zip(p1.parameters(), p2.parameters()):
        assert torch.equal(a, b)
