"""The gas of csrc/cells.h, of Gaussian cells and no grid: what it must keep, what is known exactly, and the grid beside it."""
import dataclasses
import math

import numpy as np
import pytest

from flowfield.fluid import Fluid, Settings
from flowfield.scene import SIDE, Scene
from test_gas import lumps, riemann


def total(f):
    """The amount, the momentum and the energy in the cells."""
    _m = f.measure()
    return np.array([_m["amount"], *(_m[f"along_{_a}"] for _a in "xyz"), _m["motion"] + _m["warmth"]])


@pytest.mark.parametrize("dimensions,grid", [(2, 32), (3, 16)])
@pytest.mark.parametrize("equation,inner,cut,order", [("field", 0, True, 2), ("field", 3, True, 2), ("field", 0, False, 2), ("newton", 2, True, 2), ("field", 0, True, 3), ("field", 2, True, 4)])
def test_what_is_kept(dimensions, grid, equation, inner, cut, order):
    _f = Fluid(Settings(dimensions=dimensions, grid=grid, equation=equation, inner=inner, cut=cut, tau=0.05, order=order), threads=3)
    lumps(_f)
    _many, _a, _i = len(_f.where()[1]), total(_f), _f.measure()["information"]
    _f.advance(0.5)
    _m = _f.measure()
    assert len(_f.where()[1]) == _many          # none is made and none goes
    assert np.abs(total(_f) - _a).max() < 1e-11 and _m["broken"] == 0 and _m["information"] > _i
    assert _m["most_density"] - _m["least_density"] > 0.1


@pytest.mark.parametrize("dimensions,grid", [(2, 48), (3, 16)])
def test_what_is_even_stays_so(dimensions, grid):
    """Nothing pushes a gas that is even, about a wall too, and however its cells lie."""
    _f = Fluid(Settings(dimensions=dimensions, grid=grid, start="still", heat=2.0), scene=Scene("wall circle at 40% 55% size 1.7\n"), threads=3)
    _f.advance(0.3)
    assert _f.measure()["most_speed"] < 0.02


def test_a_wind_is_the_same_as_none():
    """What goes with the cells is not smeared: a lump of heat is carried once through the box as it is."""
    _kept = []
    for _v in (0.0, 5.0):
        _f = Fluid(Settings(grid=64, tau=0.001, inner=3, heat=2.0, cut=False), threads=4)
        _near = np.exp(-((_f.places[0] - math.pi) ** 2 + (_f.places[1] - math.pi) ** 2) / 0.2)
        _rho = 1 / (1 + 0.5 * _near)            # as warm as it is thin: it presses on nothing
        _f.set(np.stack([_v + 0 * _near, 0 * _near]), np.eye(2)[..., None, None] * 2.0 / _rho, _rho)
        _f.advance(SIDE / 5)
        _kept.append(_f.density())
    assert np.abs(_kept[0] - _kept[1]).max() < 0.02 and _kept[1].min() < 0.7


@pytest.mark.parametrize("dimensions,inner,equation", [(2, 0, "field"), (2, 3, "newton"), (3, 2, "field")])
def test_sound(dimensions, inner, equation):
    _s = Settings(dimensions=dimensions, grid=24 if dimensions == 3 else 96, inner=inner, equation=equation, heat=1.0, tau=0.002)
    _f, _g, _e = Fluid(_s, threads=4), 1 + 2 / (dimensions + inner), 1e-3
    _w = _e * np.sin(_f.places[0])
    _t = np.eye(dimensions)[(...,) + (None,) * dimensions] * (1 + (_g - 1) * _w)
    _f.set(np.stack([math.sqrt(_g) * _w] + [0 * _w] * (dimensions - 1)), _t, 1 + _w)
    _phase = lambda: np.angle(np.fft.fft(_f.density().mean(tuple(range(1, dimensions))))[1])      # noqa: E731
    _before = _phase()
    _f.advance(1.0)
    assert abs((_before - _phase()) % (2 * math.pi) - math.sqrt(_g)) < (0.02 if dimensions == 3 else 0.004)


@pytest.mark.parametrize("equation", ["field", "newton"])
def test_a_shock(equation):
    """Sod's tube, as of the grid, with 128 cells a side."""
    _f = Fluid(Settings(grid=128, inner=3, equation=equation, heat=1.0, tau=0.002), threads=4)
    _x = _f.places[0]
    _dense = np.abs(_x - math.pi) < math.pi / 2
    _rho, _p = np.where(_dense, 1.0, 0.125), np.where(_dense, 1.0, 0.1)
    _f.set(np.zeros((2, *_x.shape)), np.eye(2)[..., None, None] * _p / _rho, _rho)
    _f.advance(0.6)
    _to = (_x[:, 0] - 1.5 * math.pi + 0.5 * SIDE / 128) / 0.6
    _right = np.abs(_x[:, 0] - 1.5 * math.pi) < 0.45 * math.pi
    assert np.abs(_f.density().mean(1) - riemann(_to, (1, 0, 1), (0.125, 0, 0.1), 1.4))[_right].mean() < 0.016


@pytest.mark.parametrize("equation,tau,order", [("field", 0.05, 2), ("field", 0.6, 2), ("newton", 0.05, 2), ("field", 0.6, 3), ("field", 0.6, 4)])
def test_a_shear_wave(equation, tau, order):
    """It presses on nothing, so it goes as in the fluid that keeps its density, which has no error of places."""
    _left = []
    for _gas in (False, True):
        _f = Fluid(Settings(grid=64, gas=_gas, equation=equation, tau=tau, close=1e-6, order=order), threads=2)
        _y = 1e-3 * np.sin(2 * _f.places[0])
        _f.set(np.stack([0 * _y, _y]))
        _f.advance(1.0)
        _left.append(2 * (_f.fields()[0][1] * np.sin(2 * _f.places[0])).mean() / 1e-3)
    assert abs(_left[0] - _left[1]) < 0.008      # a quarter of it with twice as many cells a side


def test_as_on_a_grid():
    """An uneven gas, on a grid twice as fine."""
    _u = []
    for _by, _grid in (("cells", 64), ("grid", 128)):
        _f = Fluid(Settings(grid=_grid, by=_by, inner=3, heat=2.0, tau=0.02), threads=4)
        lumps(_f, size=0.15)
        _f.advance(0.5)
        _u.append(_f.fields()[0][:, ::_grid // 64, ::_grid // 64])
    assert np.sqrt(((_u[0] - _u[1]) ** 2).mean()) < 0.03 * np.sqrt((_u[1] ** 2).mean())


@pytest.mark.parametrize("equation,order", [("field", 2), ("newton", 2), ("field", 3)])
def test_a_wall_takes_what_the_gas_loses(equation, order):
    _f = Fluid(Settings(grid=48, equation=equation, order=order, start="layers"), scene=Scene("start layers\nwall circle at 50% 30% size 1.2\n"), threads=2)
    _a = total(_f)
    _f.push()
    _f.advance(0.5)
    _b = total(_f)
    assert abs(_b[0] - _a[0]) < 1e-12 and abs(_b[4] - _a[4]) < 1e-11
    assert np.abs(_f.push() - (_a[1:3] - _b[1:3]) * SIDE**2).max() < 1e-10
    assert np.abs(_f.fields()[0][:, _f.solid > 0.99]).max() < 0.05


def test_what_turns_goes_with_its_cells_and_takes_the_gas_along():
    _f = Fluid(Settings(grid=48, heat=2.0, tau=0.05), scene=Scene("start still\nwall box at 50% 50% size 3 0.6 turning 1\n"), threads=2)
    _out = lambda: np.sort(np.hypot(*(_f.where()[2] - math.pi)))                                      # noqa: E731
    _before = _out()
    _f.advance(1.5)
    assert np.abs(_out() - _before).max() < 1e-6                                                      # as stiff as it was
    _at, _u = _f.where()[0] - math.pi, _f.fields()[0]
    _x, _y = (_p - math.pi for _p in _f.places)
    assert (_x * _u[1] - _y * _u[0]).mean() > 0.01
    _turned = np.stack([np.cos(1.5) * _at[0] + np.sin(1.5) * _at[1], np.cos(1.5) * _at[1] - np.sin(1.5) * _at[0]])
    assert not ((np.abs(_turned[0]) < 1.4) & (np.abs(_turned[1]) < 0.2)).any()                        # none of the gas is in it


@pytest.mark.parametrize("order", [2, 3, 4])
@pytest.mark.parametrize("dimensions,grid", [(2, 64), (3, 16)])
def test_a_wall_and_a_wind(order, dimensions, grid):
    _f = Fluid(Settings(dimensions=dimensions, grid=grid, order=order, heat=2.0, tau=0.004), scene=Scene("wind 1 0\nwall circle at 30% 51% size 1.4\n"), threads=4)
    _f.advance(0.5)
    _m = _f.measure()
    assert _m["broken"] == 0 and 0.3 < _m["least_density"] < _m["most_density"] < 3 and _m["held_back"] < 0.02


@pytest.mark.parametrize("equation", ["field", "newton"])
def test_a_warm_wall_warms(equation):
    _f = Fluid(Settings(grid=48, equation=equation, start="still", heat=2.0, tau=0.05), scene=Scene("start still\nwall circle at 50% 50% size 1.5 heat 4\n"), threads=2)
    _a = total(_f)
    _f.advance(1.0)
    _t = _f.measure()
    assert total(_f)[4] > _a[4] + 0.02 and 2.3 < _t["most_heat"] < 4.01


@pytest.mark.parametrize("order", [2, 4])
def test_power(order):
    _f = Fluid(Settings(grid=32, order=order, start="random", power=0.7, heat=2.0), threads=3)
    _a = total(_f)
    _f.advance(0.5)
    assert np.abs(total(_f) - _a - [0, 0, 0, 0, 0.35]).max() < 1e-11


def test_follow():
    _s = Scene("wall circle at 50% 30% size 1.2\nstart layers\n")
    _f = Fluid(Settings(grid=32), scene=_s, threads=2)
    _f.advance(0.1)
    _a, _x = total(_f), _f.where()[0]
    _f.follow(dataclasses.replace(_f.settings, tau=0.3), _s)
    assert np.abs(total(_f) - _a).max() < 1e-12
    _f.advance(0.2)
    _f.follow(_f.settings, Scene("wall circle at 50% 60% size 1.2\n"))      # the wall is elsewhere: they are laid about it
    assert np.hypot(*(_f.where()[0] - [[math.pi], [0.6 * SIDE]])).min() > 0.6
    _f.advance(0.3)
    _u = _f.fields()[0]
    _f.follow(dataclasses.replace(_f.settings, by="grid"), _f.scene)
    assert np.sqrt(((_f.fields()[0] - _u) ** 2).mean()) < 0.05 and _x.shape[0] == 2
    _f.advance(0.35)
