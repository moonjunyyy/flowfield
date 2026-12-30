"""The gas of csrc/cells.h, of Gaussian cells of the same amount and no grid: what it must keep, what is known exactly, and the grid beside it."""
import dataclasses
import math

import numpy as np
import pytest

from flowfield.deck import FlowDeck
from flowfield.fluid import Fluid, Settings
from flowfield.scene import SIDE, Scene
from test_gas import lumps, riemann


def total(f):
    """The amount, the momentum and the energy in the cells."""
    _m = f.measure()
    return np.array([_m["amount"], *(_m[f"along_{_a}"] for _a in "xyz"), _m["motion"] + _m["warmth"]])


@pytest.mark.parametrize("dimensions,grid", [(2, 32), (3, 12)])
@pytest.mark.parametrize("inner,cut", [(0, True), (3, True), (0, False)])
def test_what_is_kept(dimensions, grid, inner, cut):
    _f = Fluid(Settings(dimensions=dimensions, grid=grid, inner=inner, cut=cut, tau=0.05), threads=3)
    lumps(_f)
    _many, _a = _f.where()[0].shape, total(_f)
    _f.advance(0.5)
    _m = _f.measure()
    assert _f.where()[0].shape == _many         # none is made and none goes, and all are of the same amount
    assert np.abs(total(_f) - _a).max() < 1e-11 and _m["broken"] == 0 and _m["uneven"] < 1e-3


def test_what_is_even_stays_so():
    _f = Fluid(Settings(grid=48, start="still", heat=2.0), threads=3)
    _f.advance(0.3)
    assert _f.measure()["most_speed"] < 1e-10


def test_a_wall_does_not_stir_what_is_still():
    """The cells before a wall lie as they can, so they stir: the energy of it is a small part of the heat, and it does not grow."""
    _f = Fluid(Settings(grid=32, start="still", heat=2.0, tau=0.01), scene=Scene("start still\nwall circle at 50% 50% size 1.7\n"), threads=4)
    _motion = []
    for _t in (0.5, 1.0, 2.0):
        _f.advance(_t)
        _motion.append(_f.measure()["motion"])
    assert max(_motion) < 1e-3 and _motion[-1] < 2 * _motion[0] + 1e-4


@pytest.mark.parametrize("inner", [0, 3])
def test_sound(inner):
    """No term of the scheme is a pressure: that every cell keeps its amount carries sound, as fast as it goes."""
    _off = []
    for _grid in (32, 64):
        _f, _g, _e = Fluid(Settings(grid=_grid, inner=inner, heat=1.0, tau=0.002), threads=4), 1 + 2 / (2 + inner), 1e-2
        _w = _e * np.sin(_f.places[0])
        _f.set(np.stack([math.sqrt(_g) * _w, 0 * _w]), np.eye(2)[..., None, None] * (1 + (_g - 1) * _w), 1 + _w)
        _phase = lambda: np.angle(np.fft.fft(_f.fields()[0][0].mean(1))[1])      # noqa: E731
        _before = _phase()
        _f.advance(1.0)
        _off.append(abs((_before - _phase()) % (2 * math.pi) / math.sqrt(_g) - 1))
    assert _off[0] < 0.08 and _off[1] < 0.05


def test_a_shock():
    """Sod's tube, as of the grid."""
    _f = Fluid(Settings(grid=64, inner=3, heat=1.0, tau=0.002), threads=4)
    _x = _f.places[0]
    _dense = np.abs(_x - math.pi) < math.pi / 2
    _rho, _p = np.where(_dense, 1.0, 0.125), np.where(_dense, 1.0, 0.1)
    _f.set(np.zeros((2, *_x.shape)), np.eye(2)[..., None, None] * _p / _rho, _rho)
    _f.advance(0.6)
    _to = (_x[:, 0] - 1.5 * math.pi + 0.5 * SIDE / 64) / 0.6
    _right = np.abs(_x[:, 0] - 1.5 * math.pi) < 0.45 * math.pi
    assert np.abs(_f.density().mean(1) - riemann(_to, (1, 0, 1), (0.125, 0, 0.1), 1.4))[_right].mean() < 0.04


def test_a_shear_wave():
    """It presses on nothing, so it goes as in the fluid that keeps its density; what it is off goes with the square of the side of a cell."""
    def _left(**more):
        _f = Fluid(Settings(tau=0.05, close=1e-6, cut=False, **more), threads=4)
        _y = 1e-2 * np.sin(2 * _f.places[0])
        _f.set(np.stack([0 * _y, _y]))
        _f.advance(1.0)
        return 2 * (_f.fields()[0][1] * np.sin(2 * _f.places[0])).mean() / 1e-2
    _is = _left(grid=64, gas=False)
    _off = [abs(_left(grid=_g) - _is) for _g in (32, 64)]
    assert _off[0] < 0.025 and _off[1] < 0.45 * _off[0]


def test_as_on_a_grid():
    """An uneven gas, on a grid twice as fine."""
    _u = []
    for _by, _grid in (("cells", 64), ("grid", 128)):
        _f = Fluid(Settings(grid=_grid, by=_by, inner=3, heat=2.0, tau=0.02), threads=4)
        lumps(_f, size=0.15)
        _f.advance(0.5)
        _u.append(_f.fields()[0][:, ::_grid // 64, ::_grid // 64])
    assert np.sqrt(((_u[0] - _u[1]) ** 2).mean()) < 0.15 * np.sqrt((_u[1] ** 2).mean())


def test_a_wall_takes_what_the_gas_loses():
    _f = Fluid(Settings(grid=48, start="layers"), scene=Scene("start layers\nwall circle at 50% 30% size 1.2\n"), threads=2)
    _a = total(_f)
    _f.push()
    _f.advance(0.5)
    _b = total(_f)
    assert abs(_b[0] - _a[0]) < 1e-12 and abs(_b[4] - _a[4]) < 1e-11
    assert np.abs(_f.push() - (_a[1:3] - _b[1:3]) * SIDE**2).max() < 1e-10
    assert np.abs(_f.fields()[0][:, _f.solid > 0.99]).max() < 0.05


def test_what_turns_takes_the_gas_along():
    _f = Fluid(Settings(grid=48, heat=2.0, tau=0.05), scene=Scene("start still\nwall box at 50% 50% size 3 0.6 turning 1\n"), threads=3)
    _f.advance(1.5)
    _at, _u = _f.where()[0] - math.pi, _f.fields()[0]
    _x, _y = (_p - math.pi for _p in _f.places)
    assert (_x * _u[1] - _y * _u[0]).mean() > 0.01
    _turned = np.stack([np.cos(1.5) * _at[0] + np.sin(1.5) * _at[1], np.cos(1.5) * _at[1] - np.sin(1.5) * _at[0]])
    assert not ((np.abs(_turned[0]) < 1.4) & (np.abs(_turned[1]) < 0.2)).any()                        # none of the gas is in it


@pytest.mark.parametrize("dimensions,grid", [(2, 48), (3, 14)])
def test_a_wall_and_a_wind(dimensions, grid):
    _f = Fluid(Settings(dimensions=dimensions, grid=grid, heat=2.0, tau=0.004), scene=Scene("wind 1 0\nwall circle at 30% 51% size 1.4\n"), threads=4)
    _f.push()
    _f.advance(0.5)
    _m = _f.measure()
    assert _m["broken"] == 0 and 0.3 < _m["least_density"] < _m["most_density"] < 3 and _f.push()[0] > 0


def test_a_warm_wall_warms():
    _f = Fluid(Settings(grid=48, start="still", heat=2.0, tau=0.05), scene=Scene("start still\nwall circle at 50% 50% size 1.5 heat 4\n"), threads=3)
    _a = total(_f)
    _f.advance(1.0)
    assert total(_f)[4] > _a[4] + 0.02 and 2.3 < _f.measure()["most_heat"] < 4.01


def pressed(edges, by, until=200):
    """A warm place in the middle of a box: the pressure over that at the beginning, and the cells before and after."""
    _d = FlowDeck(f'size(x=60, y=60)\nfluid(air)\nmesh(1.875)\nbegin("still")\nheater("h", 600, at=(30, 30), diameter=16)\n{edges}\nmodel("field", by="{by}")\n')
    _f = Fluid(_d.flow, scene=_d.scene, threads=4)
    _many = _f.where()[0].shape[1] if by == "cells" else 0
    _f.advance(until * 1e-9 / _d.units.time)
    _p = _f.density() * np.trace(_f.fields()[2]) / 4
    return _p[_f.solid < 0.01].mean(), _many, _f.where()[0].shape[1] if by == "cells" else 0


@pytest.mark.parametrize("by", ["cells", "grid"])
def test_a_side_is_a_wall_or_is_open(by):
    """Between walls what is warmed presses more; where the box is open it goes out, as whole cells, and the pressure is that outside."""
    _p, _before, _after = pressed('edge("all", "wall")', by)
    assert _p > 1.2 and _before == _after
    _p, _before, _after = pressed('edge("all", "open")', by)
    assert abs(_p - 1) < 0.06 and (by == "grid" or _after < 0.95 * _before)
    assert abs(pressed('edge("all", "open", pressure=1.3)', by)[0] - 1.3) < 0.08


@pytest.mark.parametrize("by", ["cells", "grid"])
def test_what_goes_out_does_not_come_in_at_the_other_side(by):
    """A wind takes a warm wake to the right. Where that is open, what comes in on the left is as warm as outside."""
    _near = []
    for _edge in ("", 'edge("right", "open")'):
        _d = FlowDeck(f'size(x=60, y=60)\nfluid(air)\nmesh(1.875)\nwind(100)\nheater("h", 600, at=(40, 30), diameter=14)\n{_edge}\nmodel("field", by="{by}")\n')
        _f = Fluid(_d.flow, scene=_d.scene, threads=4)
        _f.advance(400e-9 / _d.units.time)
        _t = np.trace(_f.fields()[2]) / 4
        _near.append(_t[0, 12:20].mean())
    assert abs(_near[1] - 1) < 0.03 < _near[0] - 1


def test_a_hinged_part_goes_as_the_script_has_it():
    """A part that turns about a hinge: what throws the cells back is where the picture shows it."""
    _d = FlowDeck('size(x=60, y=60)\nfluid(air)\nmesh(1.25)\nbegin("still")\nregion("bar", x=(35, 50), y=(28, 32))\naction("bar", key="f", turn=90, about=(35, 30), over=40, at=0)\n')
    _f = Fluid(_d.flow, scene=_d.scene, threads=4)
    _f.advance(60e-9 / _d.units.time)
    _x, _y = _f.where()[0] * _d.ell
    assert not ((np.abs(_x - 35) < 1.5) & (_y > 31) & (_y < 44)).any() and ((np.abs(_y - 30) < 1.5) & (_x > 39) & (_x < 49)).sum() > 8


def test_power():
    _f = Fluid(Settings(grid=32, start="random", power=0.7, heat=2.0), threads=3)
    _a = total(_f)
    _f.advance(0.5)
    assert np.abs(total(_f) - _a - [0, 0, 0, 0, 0.35]).max() < 1e-10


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
    assert np.sqrt(((_f.fields()[0] - _u) ** 2).mean()) < 0.08 and _x.shape[0] == 2
    _f.advance(0.35)
