"""The kernels against the processor's own way: in 64 bits the same, in 32 bits as near as those are. An OpenCL of the processor is enough for it, or what stands for a Mac's Metal
(LIBM00NNY_METAL, m00nny_utils/tests/fake_metal.cpp)."""
import numpy as np
import pytest
from flowfield import fluid
from flowfield.fluid import Fluid, Settings
from flowfield.native import native
from flowfield.scene import Scene
from m00nny_utils.util import devices

CARDS = [_k for _k in ("cuda", "mps", "opencl") if devices.found()[_k][0]]
needs_card = pytest.mark.skipif(not CARDS, reason="no card here")


def both(settings, scene="", time=0.3, single=False):
    """The fluid on the processor, and on a card."""
    if not single and not devices.found()[CARDS[0]][3]:
        pytest.skip("it has no 64-bit numbers")
    _all = []
    for _where in (("cpu", None), (CARDS[0], "single" if single else "double")):
        devices.want(*_where)
        try:
            _f = Fluid(settings, scene=Scene(scene) if scene else None, threads=3)
            _f.push()
            _f.advance(time)
        finally:
            devices.want()
        assert _f.on.device == _where[0] and (_where[0] == "cpu" or _f.on.single == single)
        _all.append(_f)
    return _all


def far(a, b):
    _pairs = [(_x.density(), _x.fields()[0], _x.fields()[2]) for _x in (a, b)]
    _open = a.solid < 0.01 if a.solid is not None and a.cells else slice(None)          # within what is solid there is no cell to tell of
    return max(np.abs((_p - _q)[..., _open]).max() / np.abs(_p).max() for _p, _q in zip(*_pairs) if _p is not None)


GAS = {"flat": {}, "inner": {"inner": 3}, "newton": {"equation": "newton", "inner": 1}, "bath": {"bath": True}, "driven": {"power": 1.0},
       "third": {"order": 3}, "fourth": {"order": 4, "inner": 2}, "space": {"dimensions": 3, "grid": 16}, "space newton": {"dimensions": 3, "grid": 16, "equation": "newton"}, "space fourth": {"dimensions": 3, "grid": 16, "order": 4}}


@needs_card
@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("which", list(GAS))
def test_the_grid(which, single):
    _s = Settings(**{"grid": 32, "by": "grid", "start": "random", "heat": 2.0} | GAS[which])
    _a, _b = both(_s, "start random\nwall circle at 50% 50% size 1.4\n", single=single)
    assert far(_a, _b) < (2e-5 if single else 1e-11)
    assert _a.push() == pytest.approx(_b.push(), rel=1e-4 if single else 1e-9, abs=1e-6 if single else 1e-11)
    assert _b.density().mean() == pytest.approx(_a.density().mean(), rel=1e-6 if single else 1e-13)


CELLS = {"alone": ({}, ""), "a wall": ({}, "start layers\nwall circle at 50% 50% size 1.7\n"), "a wind": ({}, "wind 1 0\nwall circle at 30% 51% size 1.4\n"), "it turns": ({"start": "still"}, "start still\nwall box at 50% 50% size 3 0.6 turning 1\n"),
         "space": ({"dimensions": 3, "grid": 12}, ""), "space and a wind": ({"dimensions": 3, "grid": 12}, "wind 1 0\nwall circle at 30% 51% size 1.4\n")}


@needs_card
@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("which", list(CELLS))
def test_the_cells(which, single):
    _settings, _scene = CELLS[which]
    _a, _b = both(Settings(**{"grid": 32, "heat": 2.0, "inner": 1, "by": "dealt"} | _settings), _scene, 0.1, single)
    _near = not single and which != "space and a wind"          # they are dealt out to a part in 10^5 (10^3 in space), and only on the same way there are two nearer than that
    assert far(_a, _b) < (1e-7 if _near else 3e-3)
    assert np.allclose(_a.push(), _b.push(), rtol=1e-6 if _near else 1e-3, atol=1e-7 if _near else 1e-3)
    assert _b.measure()["uneven"] < 1.1e-3


NET = {"second": {}, "third": {"order": 3}, "fourth": {"order": 4}, "round": {"lean": False}, "space": {"dimensions": 3, "grid": 12}, "space fourth": {"dimensions": 3, "grid": 12, "order": 4}}


@needs_card
@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("which", list(NET))
def test_what_goes_over_the_edges(which, single):
    _a, _b = both(Settings(**{"grid": 32, "heat": 2.0, "inner": 1, "start": "random"} | NET[which]), "", 0.1, single)
    assert far(_a, _b) < (1e-5 if single else 1e-6)


@needs_card
@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("scene", ["start layers\nwall circle at 50% 50% size 1.7\n", "wind 1 0\nwall circle at 30% 51% size 1.4\n"])
@pytest.mark.parametrize("settings", [{}, {"order": 4}, {"dimensions": 3, "grid": 12}])
def test_edges_beside_what_is_solid(settings, scene, single):
    """In some places a part is beside another by less than these numbers tell, and then they go different ways."""
    _a, _b = both(Settings(**{"grid": 32, "heat": 2.0, "inner": 1} | settings), scene, 0.1, single)
    assert far(_a, _b) < 2e-2
    assert np.allclose(_a.push(), _b.push(), rtol=3e-3, atol=5e-3)


@needs_card
def test_in_32_bits_the_cells_keep_what_they_have():
    _a, _b = both(Settings(grid=32, heat=2.0, start="random"), "", 2.0, True)
    _m, _n = _a.measure(), _b.measure()
    assert _n["motion"] + _n["warmth"] == pytest.approx(_m["motion"] + _m["warmth"], rel=1e-5)
    assert far(_a, _b) < 5e-3


@needs_card
def test_in_32_bits_nothing_leaks():
    """Some hundred steps: what is kept stays, and no side is rounded to more than the other."""
    _a, _b = both(Settings(grid=32, by="grid", start="random", heat=2.0, equation="newton"), "", 4.0, True)
    _m, _n = _a.measure(), _b.measure()
    assert abs(_b.density().mean() - 1) < 1e-7
    assert _n["motion"] + _n["warmth"] == pytest.approx(_m["motion"] + _m["warmth"], rel=1e-6)
    assert far(_a, _b) < 1e-4


@needs_card
def test_it_goes_on_where_it_is_told():
    if not devices.found()[CARDS[0]][3]:
        pytest.skip("it has no 64-bit numbers")
    _f = Fluid(Settings(grid=32, by="grid", start="random", heat=2.0), threads=2)
    _f.advance(0.1)
    _u = _f.fields()[0].copy()
    try:
        devices.want(CARDS[0], "double")
        _f.settle()
        assert _f.on.device == CARDS[0] and np.allclose(_f.fields()[0], _u, rtol=1e-12)
        _f.advance(0.2)
        devices.want("cpu")
        _f.settle()
        assert _f.on.device == "cpu"
    finally:
        devices.want()
    _f.advance(0.3)
    _other = Fluid(Settings(grid=32, by="grid", start="random", heat=2.0), threads=2)
    for _t in (0.1, 0.2, 0.3):
        _other.advance(_t)
    assert far(_f, _other) < 1e-11


def test_what_has_no_kernels_stays(monkeypatch):
    monkeypatch.setattr(devices, "found", lambda: {"opencl": ("a card", "", True, True), "cuda": ("", "none", False, False)})
    devices.want("opencl")
    try:
        assert Fluid(Settings(grid=16, gas=False), threads=1).on.device == "cpu"
    finally:
        devices.want()


def test_cuda_takes_the_kernels():
    try:
        _ptx = [native.cuda_ptx(_single) for _single in (False, True)]
    except RuntimeError as _error:
        pytest.skip(str(_error))
    for _name in ("faces", "stairs", "flows", "holds", "deal_flat", "deal_solid", "parts_solid", "net_flat", "net_solid", "net_slopes", "net_gives", "net_gathers"):
        assert all(f".entry {_name}(" in _p for _p in _ptx)


def test_it_is_here_until_a_card_is_chosen(monkeypatch):
    monkeypatch.setattr(devices, "found", lambda: {"cuda": ("a card", "", True, True), "opencl": ("", "none", False, False)})
    _where = lambda **_s: fluid.Fluid._where(type("F", (), {"settings": Settings(**_s), "cells": Settings(**_s).by != "grid"}))      # noqa: E731
    assert _where(grid=512, by="grid").device == "cpu" and _where(dimensions=3, grid=64).device == "cpu"
    devices.want("cuda")
    try:
        assert _where(grid=32, by="grid") == _where(grid=32, by="dealt") == devices.On("cuda", True, "a card")
        assert _where(grid=32).device == "cuda"
    finally:
        devices.want()
