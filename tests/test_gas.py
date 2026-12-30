"""The gas of csrc/gas.h: what it must keep, and what is known of it exactly."""
import dataclasses
import math

import numpy as np
import pytest

from flowfield.fluid import PAIRS, Fluid, Settings
from flowfield.scene import SIDE, Scene


def total(f):
    """Mass, momentum and energy in the box."""
    _rho, (_u, _, _t), _m = f.density(), f.fields(), f.measure()
    return np.array([_rho.mean(), *(_rho * _u).mean(tuple(range(1, _u.ndim))), _m["motion"] + _m["warmth"]])


def lumps(f, seed=1, size=0.3):
    """A gas that is uneven in everything."""
    _r, _d = np.random.default_rng(seed), f.settings.dimensions
    _wave = lambda: sum(_r.normal() * np.sin(sum(int(_k) * _x for _k, _x in zip(_r.integers(-2, 3, _d), f.places)) + _r.uniform(0, 6)) for _ in range(4)) / 2      # noqa: E731
    _t = np.eye(_d)[(...,) + (None,) * _d] * f.settings.heat * np.exp(size * _wave())
    _a = 0.3 * size * f.settings.heat * _wave()
    _t[0, 1] += _a
    _t[1, 0] += _a
    f.set(np.stack([size * _wave() for _ in range(_d)]), _t, np.exp(size * _wave()))


@pytest.mark.parametrize("dimensions,grid", [(2, 32), (3, 16)])
@pytest.mark.parametrize("equation,inner,cut,order", [("field", 0, True, 2), ("field", 3, True, 2), ("field", 0, False, 2), ("newton", 2, True, 2), ("field", 0, True, 3),
                                                      ("field", 2, True, 4), ("field", 0, False, 3)])
def test_what_is_kept(dimensions, grid, equation, inner, cut, order):
    _f = Fluid(Settings(dimensions=dimensions, grid=grid, gas=True, by="grid", equation=equation, inner=inner, cut=cut, tau=0.05, order=order), threads=3)
    lumps(_f)
    _a, _i = total(_f), _f.measure()["information"]
    _f.advance(0.5)
    _b, _m = total(_f), _f.measure()
    assert np.abs(_b - _a).max() < 1e-12 and _m["broken"] == 0 and _m["information"] > _i
    assert np.ptp(_f.density()) > 0.1


@pytest.mark.parametrize("equation", ["field", "newton"])
def test_the_threads_change_nothing(equation):
    _all = []
    for _threads in (1, 3):
        _f = Fluid(Settings(dimensions=3, grid=16, gas=True, by="grid", equation=equation), threads=_threads)
        lumps(_f)
        _f.advance(0.1)
        _all.append(_f.fields()[0])
    assert np.abs(_all[0] - _all[1]).max() < 1e-10


@pytest.mark.parametrize("axis,order", [(0, 2), (1, 2), (2, 2), (1, 3), (2, 4)])
def test_no_direction_is_another(axis, order):
    """The same gas with its axes changed round runs the same."""
    _runs = []
    for _turn in (0, axis):
        _f = Fluid(Settings(dimensions=3, grid=16, gas=True, by="grid", order=order), threads=2)
        lumps(_f)
        _u, _, _t = _f.fields()
        _move = lambda _a, _n: np.moveaxis(_a, list(range(_n, _n + 3)), [_n + (_i + _turn) % 3 for _i in range(3)])      # noqa: B023, E731
        _f.set(_move(np.roll(_u, _turn, 0), 1), _move(np.roll(_t, (_turn, _turn), (0, 1)), 2), _move(_f.density(), 0))
        _f.advance(0.2)
        _back = lambda _a: np.moveaxis(_a, [(_i + _turn) % 3 for _i in range(3)], [0, 1, 2])      # noqa: B023, E731
        _runs.append(_back(_f.density()))
    assert np.abs(_runs[0] - _runs[1]).max() < 1e-6


@pytest.mark.parametrize("dimensions,inner,equation", [(2, 0, "field"), (2, 3, "field"), (3, 2, "field"), (2, 3, "newton")])
def test_sound(dimensions, inner, equation):
    """A weak wave comes round at sqrt((1 + 2 / freedom) heat)."""
    _s = Settings(dimensions=dimensions, grid=48 if dimensions == 3 else 96, gas=True, by="grid", inner=inner, equation=equation, heat=1.0, tau=0.002)
    _f, _g, _e = Fluid(_s, threads=4), 1 + 2 / (dimensions + inner), 1e-3
    _w = _e * np.sin(_f.places[0])
    _t = np.eye(dimensions)[(...,) + (None,) * dimensions] * (1 + (_g - 1) * _w)
    _f.set(np.stack([math.sqrt(_g) * _w] + [0 * _w] * (dimensions - 1)), _t, 1 + _w)
    _time = 1.0
    _f.advance(_time)
    _turned = np.angle(np.fft.fft(_f.density().mean(tuple(range(1, dimensions))))[1]) - np.angle(np.fft.fft(_w.mean(tuple(range(1, dimensions))))[1])
    assert abs((-_turned) % (2 * math.pi) / _time - math.sqrt(_g)) < 0.003


def riemann(x, left, right, g):
    """The exact gas of no viscosity, of two states (density, velocity, pressure) that meet; x: place over time."""
    (_ra, _ua, _pa), (_rb, _ub, _pb) = left, right
    _ca, _cb = math.sqrt(g * _pa / _ra), math.sqrt(g * _pb / _rb)

    def _f(p, r, q, c):
        if p > q:
            return (p - q) * math.sqrt(2 / ((g + 1) * r) / (p + (g - 1) / (g + 1) * q))
        return 2 * c / (g - 1) * ((p / q) ** ((g - 1) / (2 * g)) - 1)
    _low, _high = 1e-9, 10 * max(_pa, _pb)
    for _ in range(200):
        _p = 0.5 * (_low + _high)
        _low, _high = (_p, _high) if _f(_p, _ra, _pa, _ca) + _f(_p, _rb, _pb, _cb) + _ub - _ua < 0 else (_low, _p)
    _u = 0.5 * (_ua + _ub + _f(_p, _rb, _pb, _cb) - _f(_p, _ra, _pa, _ca))
    _q = (g - 1) / (g + 1)
    _r1 = _ra * (_p / _pa) ** (1 / g)                       # the left one spreads, the right one is a shock
    _r2 = _rb * (_p / _pb + _q) / (_q * _p / _pb + 1)
    _shock = _ub + _cb * math.sqrt((g + 1) / (2 * g) * _p / _pb + (g - 1) / (2 * g))
    _head, _tail = _ua - _ca, _u - _ca * (_p / _pa) ** ((g - 1) / (2 * g))
    _c = 2 / (g + 1) * (_ca + (g - 1) / 2 * (_ua - x))
    return np.where(x < _head, _ra, np.where(x < _tail, _ra * (np.maximum(_c, 1e-9) / _ca) ** (2 / (g - 1)), np.where(x < _u, _r1, np.where(x < _shock, _r2, _rb))))


@pytest.mark.parametrize("equation", ["field", "newton"])
def test_a_shock(equation):
    """Sod's tube, of air in two dimensions, with tau short: the places of the shock, the contact and the fan."""
    _f = Fluid(Settings(grid=384, gas=True, by="grid", inner=3, equation=equation, heat=1.0, tau=0.001), threads=4)
    _x = _f.places[0]
    _dense = np.abs(_x - math.pi) < math.pi / 2
    _rho, _p = np.where(_dense, 1.0, 0.125), np.where(_dense, 1.0, 0.1)
    _f.set(np.zeros((2, *_x.shape)), np.eye(2)[..., None, None] * _p / _rho, _rho)
    _f.advance(0.6)
    _to = (_x[:, 0] - 1.5 * math.pi + 0.5 * SIDE / 384) / 0.6
    _right = np.abs(_x[:, 0] - 1.5 * math.pi) < 0.45 * math.pi
    _off = np.abs(_f.density()[:, 0] - riemann(_to, (1, 0, 1), (0.125, 0, 0.1), 1.4))[_right].mean()
    assert _off < 0.008 and np.ptp(_f.density(), 1).max() < 1e-12


@pytest.mark.parametrize("equation,tau,order", [("field", 0.05, 2), ("field", 0.6, 2), ("newton", 0.05, 2), ("field", 0.05, 3), ("field", 0.6, 3), ("field", 0.05, 4), ("field", 0.6, 4)])
def test_what_does_not_press_is_as_without_a_density(equation, tau, order):
    """A shear wave moves no mass: the gas and the fluid that keeps its density do the same."""
    _left = []
    for _gas in (False, True):
        _f = Fluid(Settings(grid=64, gas=_gas, by="grid", equation=equation, tau=tau, close=1e-6, order=order), threads=2)
        _y = 1e-3 * np.sin(2 * _f.places[0])
        _f.set(np.stack([0 * _y, _y]))
        _f.advance(1.0)
        _left.append(2 * (_f.fields()[0][1] * np.sin(2 * _f.places[0])).mean() / 1e-3)
    assert abs(_left[0] - _left[1]) < 0.005          # of cells: an eighth of it with twice as many


def test_a_slow_gas_keeps_its_density():
    """Layers that slide at a tenth of the speed of sound: as the fluid whose density is kept."""
    _u = []
    for _gas in (False, True):
        _s = Settings(grid=96, gas=_gas, by="grid", inner=3, equation="newton", heat=100 / 1.4, tau=0.02 * 1.4 / 100, bath=True)
        _f = Fluid(_s, threads=4)
        _f.advance(1.0)
        _u.append(_f.fields()[0])
    assert np.sqrt(((_u[0] - _u[1]) ** 2).mean()) < 0.03


def test_a_short_tau_is_navier_stokes():
    _u = []
    for _equation in ("field", "newton"):
        _f = Fluid(Settings(grid=64, gas=True, by="grid", inner=3, equation=_equation, heat=2.0, tau=0.01), threads=4)
        lumps(_f, size=0.15)
        _f.advance(0.5)
        _u.append(_f.fields()[0])
    assert np.sqrt(((_u[0] - _u[1]) ** 2).mean()) < 0.01 * np.sqrt((_u[0] ** 2).mean())


@pytest.mark.parametrize("equation", ["field", "newton"])
def test_a_wall_makes_heat_of_what_it_takes(equation):
    _f = Fluid(Settings(grid=48, gas=True, by="grid", equation=equation, start="layers"), scene=Scene("start layers\nwall circle at 50% 30% size 1.2\n"), threads=2)
    _a = total(_f)
    _f.push()
    _f.advance(0.5)
    _b = total(_f)
    assert abs(_b[0] - _a[0]) < 1e-12 and abs(_b[3] - _a[3]) < 1e-12
    assert np.abs(_f.push() - (_a[1:3] - _b[1:3]) * SIDE**2).max() < 1e-10       # what the wall was given is what the gas lost
    assert np.abs(_f.fields()[0][:, _f.solid > 0.99]).max() < 0.02


def test_follow_and_what_is_refused():
    _f = Fluid(Settings(grid=32, start="random", gas=False), threads=2)
    _f.advance(0.1)
    _u = _f.fields()[0]
    _f.follow(dataclasses.replace(_f.settings, gas=True, by="grid"))
    assert np.abs(_f.fields()[0] - _u).max() < 1e-12
    lumps(_f)
    _rho = _f.density().copy()
    _f.follow(dataclasses.replace(_f.settings, tau=0.3))
    assert np.abs(_f.density() - _rho).max() < 1e-12
    _f.follow(dataclasses.replace(_f.settings, gas=False))
    _f.advance(_f.time + 0.05)
    with pytest.raises(ValueError):
        _f.push()
    assert len(PAIRS[2]) == 3


@pytest.mark.parametrize("dimensions,grid,order", [(2, 32, 2), (2, 32, 4), (3, 16, 3)])
def test_power(dimensions, grid, order):
    """The energy grows by the power, and nothing else that is kept by anything."""
    _f = Fluid(Settings(dimensions=dimensions, grid=grid, gas=True, by="grid", order=order, start="random", power=0.7, heat=2.0), threads=3)
    _a = total(_f)
    _f.advance(0.5)
    assert np.abs(total(_f) - _a - np.array([0.0] * (1 + dimensions) + [0.35])).max() < 1e-11


@pytest.mark.parametrize("order", [2, 3, 4])
def test_the_start_of_every_order_is_the_same_gas(order):
    """With a short tau the cumulants beyond Theta have nothing to say."""
    _u = []
    for _order in (2, order):
        _f = Fluid(Settings(grid=64, gas=True, by="grid", heat=2.0, tau=0.01, order=_order), threads=4)
        lumps(_f, size=0.15)
        _f.advance(0.5)
        _u.append(_f.fields()[0])
    assert np.sqrt(((_u[0] - _u[1]) ** 2).mean()) < 0.01 * np.sqrt((_u[0] ** 2).mean())


@pytest.mark.parametrize("order", [2, 3, 4])
@pytest.mark.parametrize("dimensions,grid", [(2, 64), (3, 24)])
def test_a_wall_and_a_wind(order, dimensions, grid):
    """What a user does first: a ball that stands still and is blown at from the first moment."""
    _s = Scene("wind 1 0\nwall circle at 30% 51% size 1\n")
    _f = Fluid(Settings(dimensions=dimensions, grid=grid, gas=True, by="grid", order=order, heat=2.0, tau=0.004), scene=_s, threads=4)
    _f.advance(0.5)
    _m = _f.measure()
    assert _m["broken"] == 0 and 0.3 < _m["least_density"] < _m["most_density"] < 3 and _m["held_back"] < 0.02


def test_the_pressure():
    """With the density kept it is what is left of the forces; of a gas it is what those of a slow fluid are."""
    for _equation in ("field", "newton"):
        _f = Fluid(Settings(grid=48, gas=False, start="random", equation=_equation, heat=1.0, tau=0.05), threads=2)
        _f.advance(0.3)
        _u, _, _t = _f.fields()
        _k = np.stack(np.meshgrid(np.fft.fftfreq(48, 1 / 48), np.fft.fftfreq(48, 1 / 48), indexing="ij"))
        _less = lambda _a: np.fft.ifft2(1j * _k * np.fft.fft2(_a)).real                                            # noqa: B023, E731
        _p = _f.pressure()
        _forces = [-sum(_less(_u[_i] * _u[_j] + (0 if _t is None else _t[_i, _j] - (_i == _j) * (_t[0, 0] + _t[1, 1]) / 2))[_j] for _j in range(2)) - _less(_p)[_i] for _i in range(2)]
        _wide = lambda _a: np.fft.ifft2(np.fft.fft2(_a) * (np.abs(_k) <= 15).all(0)).real                          # noqa: B023, E731
        _du = _f.change()[0]
        if _equation == "newton":
            _du = _du - 0.05 * np.fft.ifft2(-(_k**2).sum(0) * np.fft.fft2(_u)).real
        assert max(np.abs(_wide(_a) - _wide(_b)).max() for _a, _b in zip(_forces, _du)) < 1e-9
