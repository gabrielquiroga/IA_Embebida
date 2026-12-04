"""Tests de script02.py (KD en CIFAR-100). Corren en CPU, sin bajar CIFAR-100.

Uso:
    cd examples/knowledge_distillation
    uv run --with pytest python -m pytest tests -q
"""

import json
import sys
from pathlib import Path

import pytest
import torch

import script02
from script02 import MODELOS, VARIANTES, aumentar, entrenar, faltantes, juntar, subconjunto


@pytest.mark.parametrize("nombre, params", [
    ("resnet18", 11_220_132),
    ("resnet20", 278_324),
    ("resnet8", 83_892),
    ("cnn_32_64_128", 106_372),
    ("cnn_16_32_64", 30_196),
])
def test_parametros_de_los_modelos(nombre, params):
    m = MODELOS[nombre]()
    assert sum(p.numel() for p in m.parameters()) == params
    assert m.eval()(torch.randn(2, 3, 32, 32)).shape == (2, 100)


def test_variantes():
    assert VARIANTES == {
        "ce_todos": {"pocos": False, "T": None, "alpha": None},
        "ce_pocos": {"pocos": True, "T": None, "alpha": None},
        "kd_pocos": {"pocos": True, "T": 4.0, "alpha": 0.9},
        "kd_todos_t4": {"pocos": False, "T": 4.0, "alpha": 0.9},
        "kd_todos_t2": {"pocos": False, "T": 2.0, "alpha": 0.5},
    }


def test_subconjunto_estratificado():
    y = torch.arange(100).repeat(30)
    sub = subconjunto(y, 1000)
    assert len(sub) == 1000 and len(set(sub.tolist())) == 1000
    assert torch.bincount(y[sub], minlength=100).tolist() == [10] * 100
    assert torch.equal(sub, subconjunto(y, 1000))


def test_aumentar_sin_padding_es_identidad_o_espejo():
    x = torch.randn(16, 3, 32, 32)
    out = aumentar(x, torch.Generator().manual_seed(0), pad=0)
    assert out.shape == x.shape
    for a, b in zip(x, out):
        assert torch.equal(a, b) or torch.equal(a.flip(2), b)


@pytest.mark.parametrize("con_profesor", [False, True])
def test_entrenar_ce_y_kd_en_cpu(con_profesor):
    torch.manual_seed(0)
    X, y = torch.randn(16, 3, 32, 32), torch.arange(16) % 100
    profesor = MODELOS["cnn_16_32_64"]().eval().requires_grad_(False) if con_profesor else None
    curva = entrenar(MODELOS["cnn_16_32_64"](), X, y, X, y, pasos=2, semilla=0, lr=0.01, batch=8,
                     profesor=profesor, n_eval=2)
    assert [p for p, _ in curva] == [1, 2]
    assert all(0.0 <= a <= 1.0 for _, a in curva)


def _corrida(d, alumno, variante, semilla, acc):
    f = d / alumno / f"{variante}_s{semilla}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"alumno": alumno, "variante": variante, "semilla": semilla, "params": 10,
                             "macs": 20, "acc": acc, "curva": [[1, acc]], "tiempo_s": 1.0}))


def test_juntar_y_faltantes(tmp_path, monkeypatch):
    monkeypatch.setattr(script02, "ALUMNOS", ["resnet8"])
    monkeypatch.setattr(script02, "SEMILLAS", [0, 1])
    (tmp_path / "profesor.json").write_text(json.dumps({"params": 1, "macs": 2, "acc": 0.78, "curva": [],
                                                        "tiempo_s": 3.0}))
    for v in VARIANTES:
        _corrida(tmp_path, "resnet8", v, 1, 0.6)
        if v != "kd_pocos":
            _corrida(tmp_path, "resnet8", v, 0, 0.5)

    assert faltantes(tmp_path) == ["resnet8 kd_pocos s0"]

    r = juntar(tmp_path)
    assert r["profesor"]["acc"] == 0.78
    assert r["alumnos"]["resnet8"]["params"] == 10
    assert r["alumnos"]["resnet8"]["variantes"]["ce_todos"]["acc"] == [0.5, 0.6]
    assert r["alumnos"]["resnet8"]["variantes"]["kd_pocos"]["acc"] == [0.6]
    assert r["config"]["semillas"] == [0, 1]


# --- La CLI no mezcla pruebas con resultados ni pisa los de referencia ------------------------------

def _datos_falsos(dev, train=True):
    g = torch.Generator().manual_seed(0)
    Xtr, Xte = torch.randn(64, 3, 32, 32, generator=g), torch.randn(16, 3, 32, 32, generator=g)
    ytr, yte = torch.arange(64) % 100, torch.arange(16) % 100
    return (Xtr, ytr, Xte, yte) if train else (Xte, yte)


@pytest.fixture
def rutas(tmp_path, monkeypatch):
    """script02 escribe todo dentro de tmp_path, con datos falsos y 2 pasos por corrida."""
    monkeypatch.setattr(script02, "AQUI", tmp_path)
    monkeypatch.setattr(script02, "ENTRENADOS", tmp_path / "entrenados")
    monkeypatch.setattr(script02, "CORRIDAS", tmp_path / "outputs" / "kd_cifar100")
    monkeypatch.setattr(script02, "JSON_FINAL", tmp_path / "outputs" / "kd_cifar100.json")
    monkeypatch.setattr(script02, "cargar_cifar100", _datos_falsos)
    monkeypatch.setattr(script02, "pasos_por", lambda epocas: 2)
    return tmp_path


def _main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["script02.py", *args])
    script02.main()


def test_prueba_con_otras_epocas_no_se_mezcla_con_las_corridas(rutas, monkeypatch):
    oficial = script02.CORRIDAS / "cnn_16_32_64" / "ce_todos_s0.json"
    _main(monkeypatch, "--alumno", "cnn_16_32_64", "--variante", "ce_todos", "--epocas", "1")
    assert not oficial.exists()
    assert list((rutas / "outputs").rglob("ce_todos_s0.json"))
    assert not list(rutas.rglob("*.pth"))
    _main(monkeypatch, "--alumno", "cnn_16_32_64", "--variante", "ce_todos")  # la de verdad no se saltea
    assert json.loads(oficial.read_text())["epocas"] == script02.EPOCAS


def test_profesor_de_prueba_no_queda_como_el_de_entrenados(rutas, monkeypatch):
    _main(monkeypatch, "--profesor", "--epocas_profesor", "1")
    assert not (script02.ENTRENADOS / "profesor_resnet18.pth").exists()
    # las corridas de KD de esa prueba usan ese profesor, y el alumno tampoco va a entrenados/
    _main(monkeypatch, "--alumno", "cnn_16_32_64", "--variante", "kd_todos_t2", "--epocas_profesor", "1")
    assert list((rutas / "outputs").rglob("kd_todos_t2_s0.json"))
    assert not (script02.ENTRENADOS / "cnn_16_32_64_kd_todos_t2.pth").exists()


def test_juntar_con_faltantes_no_pisa_el_json_final(rutas, monkeypatch):
    script02.JSON_FINAL.parent.mkdir(parents=True)
    script02.JSON_FINAL.write_text('{"de_referencia": true}')
    _corrida(script02.CORRIDAS, "resnet8", "ce_todos", 0, 0.5)
    _main(monkeypatch, "--juntar")
    assert json.loads(script02.JSON_FINAL.read_text()) == {"de_referencia": True}
    assert json.loads((script02.CORRIDAS / "juntado.json").read_text())["alumnos"]["resnet8"]["params"] == 10


def test_juntar_completo_escribe_el_json_final(rutas, monkeypatch):
    monkeypatch.setattr(script02, "ALUMNOS", ["resnet8"])
    monkeypatch.setattr(script02, "SEMILLAS", [0])
    script02.CORRIDAS.mkdir(parents=True)
    (script02.CORRIDAS / "profesor.json").write_text(json.dumps({"params": 1, "macs": 2, "acc": 0.78, "curva": [],
                                                                 "tiempo_s": 3.0}))
    for v in VARIANTES:
        _corrida(script02.CORRIDAS, "resnet8", v, 0, 0.5)
    _main(monkeypatch, "--juntar")
    assert json.loads(script02.JSON_FINAL.read_text())["profesor"]["acc"] == 0.78


def test_descarga_cortada_no_deja_archivo_roto(tmp_path, monkeypatch):
    def cortada(url, destino):
        Path(destino).write_bytes(b"PAR1 a medias")
        raise ConnectionError("se cortó")
    monkeypatch.setattr(script02.urllib.request, "urlretrieve", cortada)
    with pytest.raises(ConnectionError):
        script02.descargar_cifar100(tmp_path)
    assert list(tmp_path.iterdir()) == []
