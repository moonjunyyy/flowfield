"""The equations as they stand in flow.h, written a second time in numpy (by the slope of each field, not of the products),
what they must keep, and what a small wave does."""
import dataclasses
import itertools
import math

import numpy as np
import pytest

from flowfield.fluid import Fluid, Settings


def slopes(a, d):
    """d_j of a real field over the last d axes: a new first axis j."""
    _n = a.shape[-1]
    _k = np.meshgrid(*(np.fft.fftfreq(_n, 1 / _n),) * d, indexing="ij")
    _axes = tuple(range(-d, 0))
    _f = np.fft.fftn(a, axes=_axes)
    return np.stack([np.fft.ifftn(1j * _q * _f, axes=_axes).real for _q in _k])


def kept(a, d):
    """Only the wave numbers below a third of the grid."""
    _n = a.shape[-1]
    _k = np.meshgrid(*(np.fft.fftfreq(_n, 1 / _n),) * d, indexing="ij")
    _axes = tuple(range(-d, 0))
    return np.fft.ifftn(np.fft.fftn(a, axes=_axes) * np.all([np.abs(_q) <= (_n - 1) // 3 for _q in _k], axis=0), axes=_axes).real


def cut(t, tau):
    """D[Theta] = 2 A / (1/tau + sqrt(3 A)) of A = - div(Theta grad), A as the whole matrix k . Theta^(k - k') k'."""
    _d, _n = t.shape[0], t.shape[-1]
    _K, _box = (_n - 1) // 3, tuple(range(-_d, 0))
    _k = np.stack(np.meshgrid(*(np.arange(-_K, _K + 1),) * _d, indexing="ij"), -1).reshape(-1, _d)
    _f = np.fft.fftn(t, axes=_box) / _n**_d
    _A = sum(_k[:, None, _i] * _f[(_i, _j, *np.moveaxis(_k[:, None] - _k[None], -1, 0))] * _k[None, :, _j] for _i in range(_d) for _j in range(_d))
    _w, _v = np.linalg.eigh(_A)
    _w = np.maximum(_w, 0)
    _part = _f[(slice(None), slice(None), *_k.T)]
    _part = np.einsum("kl,l,ijl->ijk", _v, 2 * _w / (1 / tau + np.sqrt(3 * _w)), np.einsum("kl,ijk->ijl", _v.conj(), _part))
    _all = np.zeros_like(_f)
    _all[(slice(None), slice(None), *_k.T)] = _part
    return np.fft.ifftn(_all, axes=_box).real * _n**_d


def by_hand(u, t, s):
    _d, _n, _box = s.dimensions, s.grid, tuple(range(-s.dimensions, 0))
    _k = np.stack(np.meshgrid(*(np.fft.fftfreq(_n, 1 / _n),) * _d, indexing="ij"))
    _kk = (_k**2).sum(0)
    _L, _dt = slopes(u, _d), slopes(t, _d)                                       # [j][i], [k][i][j]
    _du = -np.einsum("j...,ji...->i...", u, _L) - np.einsum("jij...->i...", _dt)
    _f = np.fft.fftn(_du, axes=_box)
    _f -= _k * (_k * _f).sum(0) / np.where(_kk > 0, _kk, 1)
    _du = np.fft.ifftn(_f, axes=_box).real
    _round = s.heat if s.bath else np.einsum("ii...->...", t) / _d
    _dt = (-np.einsum("k...,kij...->ij...", u, _dt) - np.einsum("ki...,kj...->ij...", _L, t) - np.einsum("ik...,kj...->ij...", t, _L)
           - (t - np.eye(_d)[(...,) + (None,) * _d] * _round) / s.tau)
    if s.cut:
        _dt -= cut(t, s.tau)
    return kept(_du, _d), kept(_dt, _d)


def some_heat(d, n, seed):
    _r = np.random.default_rng(seed)
    _a = kept(np.fft.ifftn(np.fft.fftn(_r.normal(size=(d, d) + (n,) * d), axes=range(-d, 0)), axes=range(-d, 0)).real, d)
    return kept(np.eye(d)[(...,) + (None,) * d] * 1.3 + 0.1 * (_a + _a.swapaxes(0, 1)), d)


@pytest.mark.parametrize("dimensions,grid", [(2, 24), (2, 40), (3, 16), (3, 24)])
@pytest.mark.parametrize("bath,cut", [(False, True), (True, True), (False, False)])
def test_the_right_side(dimensions, grid, bath, cut):
    if cut and dimensions == 3 and grid > 16:
        pytest.skip("the matrix of A would be too large")
    _s = Settings(gas=False, dimensions=dimensions, grid=grid, start="random", tau=0.07, heat=1.3, bath=bath, cut=cut, close=1e-9)
    _f = Fluid(_s, theta=some_heat(dimensions, grid, 3), threads=3)
    _u, _, _t = _f.fields()
    _du, _dt = _f.change()
    _hu, _ht = by_hand(_u, _t, _s)
    assert np.abs(_du - _hu).max() < 1e-11 * np.abs(_hu).max()
    assert np.abs(_dt - _ht).max() < (1e-8 if cut else 1e-11) * np.abs(_ht).max()


@pytest.mark.parametrize("dimensions,grid", [(2, 40), (3, 16)])
def test_energy_is_kept_and_information_made(dimensions, grid):
    _s = Settings(gas=False, dimensions=dimensions, grid=grid, start="random", tau=0.2, heat=1.0)
    _f = Fluid(_s, threads=4)
    _u = _f.fields()[0].mean(tuple(range(-dimensions, 0)))
    _all = [_f.measure()]
    for _i in range(20):
        _f.advance(0.05 * (_i + 1), dt=0.005)
        _all.append(_f.measure())
    _energy = np.array([_m["motion"] + _m["warmth"] for _m in _all])
    assert np.abs(_energy / _energy[0] - 1).max() < 1e-9
    assert np.abs(_f.fields()[0].mean(tuple(range(-dimensions, 0))) - _u).max() < 1e-14
    assert np.all(np.diff([_m["information"] for _m in _all]) > 0)
    assert np.abs(np.einsum("ii...->...", _f.fields()[1])).max() < 1e-12


def test_the_heat_stays_a_variance():
    """Theta nearly flat at some places: D mixes with weights above 0, so the least of all directions does not fall."""
    _s = Settings(gas=False, dimensions=2, grid=32, tau=1.0, close=1e-9)
    _x = np.arange(32) * 2 * np.pi / 32
    _t = np.zeros((2, 2, 32, 32))
    _t[0, 0], _t[1, 1] = 1.02 + np.cos(_x)[:, None], 1.02 + np.cos(2 * _x)[None]
    _d = [Fluid(dataclasses.replace(_s, cut=_c), u=np.zeros((2, 32, 32)), theta=_t).change()[1] for _c in (True, False)]
    _part = _d[0] - _d[1]
    assert abs(np.einsum("ii...->...", _part).mean()) < 1e-14
    assert _part[0, 0][16].min() > 0 and _part[1, 1][:, 8].min() > 0       # where they are least


def test_what_is_given_is_what_is_gained():
    _f = Fluid(Settings(gas=False, dimensions=2, grid=32, start="random", power=0.7), threads=2)
    _a = _f.measure()
    _f.advance(0.5, dt=0.0025)
    _b = _f.measure()
    assert abs(_b["motion"] + _b["warmth"] - _a["motion"] - _a["warmth"] - 0.35) < 1e-8


@pytest.mark.parametrize("cut,least", [(False, (11, 13)), (True, (3.4, 3.7))])
def test_the_order_in_time(cut, least):
    """The fourth; the second with D, which is taken apart from the rest."""
    _s = Settings(gas=False, dimensions=2, grid=32, start="random", tau=0.1, close=1e-9, cut=cut)
    _all = []
    for _steps in (8, 16, 32, 64):
        _f = Fluid(_s, threads=2)
        _f.advance(0.4, dt=0.4 / _steps)
        _all.append(_f.fields()[0])
    _e = [np.abs(_a - _b).max() for _a, _b in zip(_all, _all[1:])]
    assert _e[0] / _e[1] > least[0] and _e[1] / _e[2] > least[1]


@pytest.mark.parametrize("cut", [True, False])
@pytest.mark.parametrize("k", [1, 3, 7])
def test_a_small_wave(k, cut):
    """u_1 = a(t) cos(k x_0): a'= - k s, s' = k heat a - s / tau - D s, by hand."""
    _s = Settings(gas=False, dimensions=2, grid=24, tau=0.3, heat=1.0, cut=cut, bath=True)
    _x = np.arange(24) * 2 * np.pi / 24
    _size = 1e-6
    _u = np.zeros((2, 24, 24))
    _u[1] = _size * np.cos(k * _x)[:, None]
    _s = dataclasses.replace(_s, close=1e-10)
    _rate = 2 * k**2 / (1 / 0.3 + np.sqrt(3) * k) if cut else 0
    _w, _v = np.linalg.eig(np.array([[0, -k], [k, -1 / 0.3 - _rate]], complex))
    _c, _off = np.linalg.solve(_v, [1, 0]), []
    for _dt in (0.005, 0.0025):
        _f = Fluid(_s, u=_u, threads=1)
        _f.advance(0.6, dt=_dt)
        _a = (_f.fields()[0][1] * np.cos(k * _x)[:, None]).mean() * 2 / _size
        _off.append(abs(_a - (_v[0] * _c * np.exp(_w * 0.6)).sum().real))
    assert _off[1] < (1e-4 if cut else 1e-7) and (not cut or 3.8 < _off[0] / _off[1] < 4.2)


def test_navier_and_stokes():
    """The vortices of Taylor and Green in two dimensions: exp(-2 nu t); and what the heat tensor gives as tau goes to 0."""
    _f = Fluid(Settings(gas=False, dimensions=2, grid=32, start="taylor-green", equation="newton", tau=0.02, heat=2.0), threads=2)
    _u = _f.fields()[0]
    _f.advance(1.0)
    assert np.abs(_f.fields()[0] - _u * np.exp(-2 * 0.04)).max() < 1e-9
    _apart = []
    for _tau in (0.02, 0.01, 0.005):
        _s = Settings(gas=False, dimensions=2, grid=32, start="random", tau=_tau, heat=0.04 / _tau, bath=True)
        _two = [Fluid(dataclasses.replace(_s, equation=_e), threads=4) for _e in ("field", "newton")]
        for _g in _two:
            _g.advance(0.5)
        _a, _b = (_g.fields()[0] for _g in _two)
        _apart.append(np.sqrt(((_a - _b) ** 2).mean()))
    assert _apart[0] / _apart[1] > 1.7 and _apart[1] / _apart[2] > 1.7


# ── the higher cumulants ──

def beyond(d, n, order, seed):
    """Fields of the 3rd and 4th cumulants, symmetric in their directions."""
    _r, _all = np.random.default_rng(seed), []
    for _m in range(3, order + 1):
        _a = kept(_r.normal(size=(d,) * _m + (n,) * d), d)
        _all.append(0.1 * sum(np.moveaxis(_a, range(_m), _p) for _p in itertools.permutations(range(_m))) / math.factorial(_m))
    return _all


@pytest.mark.parametrize("dimensions,grid", [(2, 24), (3, 16)])
@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("bath", [False, True])
def test_the_ladder(dimensions, grid, order, bath):
    """The equations of the cumulants, written out for each order and looked at through what they do to u and Theta in a short time."""
    _d, _tau, _h = dimensions, 0.3, 1.2
    _s = Settings(gas=False, dimensions=_d, grid=grid, start="random", tau=_tau, heat=_h, order=order, bath=bath, cut=False)
    _u, _t = Fluid(_s, threads=2).fields()[0], some_heat(_d, grid, 5)

    def _rates(u, t, q, r):
        _e = np.eye(_d)[(...,) + (None,) * _d]
        _L, _T, _Q = slopes(u, _d), slopes(t, _d), slopes(q, _d)                # the slope's direction first
        _f = np.fft.fftn(-np.einsum("l...,li...->i...", u, _L) - np.einsum("lil...->i...", _T), axes=range(-_d, 0))
        _k = np.stack(np.meshgrid(*(np.fft.fftfreq(grid, 1 / grid),) * _d, indexing="ij"))
        _f -= _k * (_k * _f).sum(0) / np.maximum((_k**2).sum(0), 1e-300)
        _out = t - _e * (_h if bath else np.einsum("ii...->...", t) / _d)
        _three = lambda a: a + np.einsum("ijk...->jki...", a) + np.einsum("ijk...->kij...", a)      # noqa: E731
        _du = np.fft.ifftn(_f, axes=range(-_d, 0)).real
        _dt = (-np.einsum("l...,lij...->ij...", u, _T) - np.einsum("il...,lj...->ij...", t, _L) - np.einsum("jl...,li...->ij...", t, _L)
               - np.einsum("lijl...->ij...", _Q) - _out / _tau)
        _dq = (-np.einsum("l...,lijk...->ijk...", u, _Q) - _three(np.einsum("ijl...,lk...->ijk...", q, _L)) - _three(np.einsum("il...,ljk...->ijk...", t, _T)) - q / _tau)
        if order == 3:
            return kept(_du, _d), kept(_dt, _d), kept(_dq, _d), r
        _R = slopes(r, _d)
        _dq -= np.einsum("lijkl...->ijk...", _R)
        _a, _b = np.einsum("ijkl...,lm...->ijkm...", r, _L), np.einsum("il...,ljkm...->ijkm...", t, _Q)
        _c, _g = np.einsum("ijl...,lkm...->ijkm...", q, _T), np.einsum("ij...,km...->ijkm...", _out, _out) / _tau
        _dr = -np.einsum("l...,lijkm...->ijkm...", u, _R) - r / _tau
        for _x in range(4):                     # which direction stands apart; which two do
            _rest = [_y for _y in range(4) if _y != _x]
            _dr -= np.moveaxis(_a, range(4), [*_rest, _x]) + np.moveaxis(_b, range(4), [_x, *_rest])
        for _two in itertools.combinations(range(4), 2):
            _rest = [_y for _y in range(4) if _y not in _two]
            _dr -= np.moveaxis(_c, range(4), [*_two, *_rest])
            _dr += 0.5 * np.moveaxis(_g, range(4), [*_two, *_rest])
        return kept(_du, _d), kept(_dt, _d), kept(_dq, _d), kept(_dr, _d)

    _all, _dt, _count = (_u, _t, np.zeros((_d,) * 3 + _u.shape[1:]), np.zeros((_d,) * 4 + _u.shape[1:])), 0.002, 25
    for _ in range(_count):                     # Runge-Kutta over all of it
        _a = _rates(*_all)
        _b = _rates(*(_x + 0.5 * _dt * _y for _x, _y in zip(_all, _a)))
        _c = _rates(*(_x + 0.5 * _dt * _y for _x, _y in zip(_all, _b)))
        _e = _rates(*(_x + _dt * _y for _x, _y in zip(_all, _c)))
        _all = tuple(_x + _dt / 6 * (_p + 2 * _q + 2 * _r + _w) for _x, _p, _q, _r, _w in zip(_all, _a, _b, _c, _e))
        if order == 3:
            _all = (*_all[:3], np.zeros_like(_all[3]))
    _f = Fluid(_s, u=_u, theta=_t, threads=2)
    _f._flow.step(_dt, _count)
    _x, _, _y = _f.fields()
    assert np.abs(_x - _all[0]).max() < 1e-9 and np.abs(_y - _all[1]).max() < 1e-8
    assert np.abs(_x - Fluid(_s, u=_u, theta=_t, threads=1).fields()[0]).max() > 1e-3


def test_each_order_comes_nearer_to_the_whole():
    """One small shear wave against the kinetic equation the ladder is cut from (BGK), whose wave is known from an integral."""
    _k, _tau, _n = 3, 0.3, 1600
    _t = np.linspace(0, 1.6, _n + 1)
    _g, _u = np.exp(-_t / _tau - 0.5 * (_k * _t) ** 2), np.ones(_n + 1)
    for _m in range(1, _n + 1):
        _w = _t[1] / _tau
        _u[_m] = (_g[_m] + _w * (0.5 * _g[_m] + (_g[_m - 1:0:-1] * _u[1:_m]).sum())) / (1 - 0.5 * _w)
    _x, _off = np.arange(24) * 2 * np.pi / 24, []
    for _order in (2, 3, 4):
        _v = np.zeros((2, 24, 24))
        _v[1] = 1e-5 * np.cos(_k * _x)[:, None]
        _f, _worst = Fluid(Settings(gas=False, dimensions=2, grid=24, tau=_tau, heat=1.0, order=_order, bath=True, close=1e-6), u=_v, threads=1), 0
        for _i in range(100, _n + 1, 100):
            _f.advance(_t[_i], dt=0.005)
            _worst = max(_worst, abs((_f.fields()[0][1] * np.cos(_k * _x)[:, None]).mean() * 2e5 - _u[_i]))
        _off.append(_worst)
    assert _off[0] > 1.5 * _off[1] and _off[1] > 1.2 * _off[2], _off


@pytest.mark.parametrize("order", [2, 3, 4])
def test_energy_with_a_wall(order):
    """What a wall at rest that keeps its heat takes from the motion is heat."""
    from flowfield.scene import Scene
    _s = Settings(gas=False, dimensions=2, grid=32, start="random", tau=0.2, heat=0.5, order=order)
    _f = Fluid(_s, scene=Scene("start random\nwall circle at 50% 50% size 1.5"), threads=2)
    _a = _f.measure()
    _f.advance(0.5, dt=0.0025)
    _b = _f.measure()
    assert abs(_b["motion"] + _b["warmth"] - _a["motion"] - _a["warmth"]) < 1e-6
    assert np.hypot(*_f.fields()[0])[16, 16] < 0.02 and _b["broken"] == 0


def test_going_on_with_other_settings():
    _s = Settings(gas=False, dimensions=2, grid=24, start="random", tau=0.2, heat=0.5, order=4)
    _f = Fluid(_s, threads=1)
    _f.advance(0.2)
    _u, _, _t = _f.fields()
    _f.follow(dataclasses.replace(_s, tau=0.1))
    assert np.abs(_f.fields()[0] - _u).max() < 1e-13 and np.abs(_f.fields()[2] - _t).max() < 1e-13
    _f.follow(dataclasses.replace(_s, heat=1.0, order=2))
    assert np.abs(_f.fields()[2] - 2 * _t).max() < 1e-12
