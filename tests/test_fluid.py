"""The equations as they stand in flow.h, written a second time in numpy (by the slope of each field, not of the products),
what they must keep, and what a small wave does."""
import dataclasses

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
    _s = Settings(dimensions=dimensions, grid=grid, start="random", tau=0.07, heat=1.3, bath=bath, cut=cut, close=1e-9)
    _f = Fluid(_s, theta=some_heat(dimensions, grid, 3), threads=3)
    _u, _, _t = _f.fields()
    _du, _dt = _f.change()
    _hu, _ht = by_hand(_u, _t, _s)
    assert np.abs(_du - _hu).max() < 1e-11 * np.abs(_hu).max()
    assert np.abs(_dt - _ht).max() < (1e-8 if cut else 1e-11) * np.abs(_ht).max()


@pytest.mark.parametrize("dimensions,grid", [(2, 40), (3, 16)])
def test_energy_is_kept_and_information_made(dimensions, grid):
    _s = Settings(dimensions=dimensions, grid=grid, start="random", tau=0.2, heat=1.0)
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
    _s = Settings(dimensions=2, grid=32, tau=1.0, close=1e-9)
    _x = np.arange(32) * 2 * np.pi / 32
    _t = np.zeros((2, 2, 32, 32))
    _t[0, 0], _t[1, 1] = 1.02 + np.cos(_x)[:, None], 1.02 + np.cos(2 * _x)[None]
    _d = [Fluid(dataclasses.replace(_s, cut=_c), u=np.zeros((2, 32, 32)), theta=_t).change()[1] for _c in (True, False)]
    _part = _d[0] - _d[1]
    assert abs(np.einsum("ii...->...", _part).mean()) < 1e-14
    assert _part[0, 0][16].min() > 0 and _part[1, 1][:, 8].min() > 0       # where they are least


def test_what_is_given_is_what_is_gained():
    _f = Fluid(Settings(dimensions=2, grid=32, start="random", power=0.7), threads=2)
    _a = _f.measure()
    _f.advance(0.5, dt=0.0025)
    _b = _f.measure()
    assert abs(_b["motion"] + _b["warmth"] - _a["motion"] - _a["warmth"] - 0.35) < 1e-8


def test_fourth_order():
    _s = Settings(dimensions=2, grid=32, start="random", tau=0.1, close=1e-9)
    _all = []
    for _steps in (8, 16, 32, 64):
        _f = Fluid(_s, threads=2)
        _f.advance(0.4, dt=0.4 / _steps)
        _all.append(_f.fields()[0])
    _e = [np.abs(_a - _b).max() for _a, _b in zip(_all, _all[1:])]
    assert _e[0] / _e[1] > 11 and _e[1] / _e[2] > 13


@pytest.mark.parametrize("cut", [True, False])
@pytest.mark.parametrize("k", [1, 3, 7])
def test_a_small_wave(k, cut):
    """u_1 = a(t) cos(k x_0): a'= - k s, s' = k heat a - s / tau - D s, by hand."""
    _s = Settings(dimensions=2, grid=24, tau=0.3, heat=1.0, cut=cut, bath=True)
    _x = np.arange(24) * 2 * np.pi / 24
    _size = 1e-6
    _u = np.zeros((2, 24, 24))
    _u[1] = _size * np.cos(k * _x)[:, None]
    _f = Fluid(_s, u=_u, threads=1)
    _rate = 2 * k**2 / (1 / 0.3 + np.sqrt(3) * k) if cut else 0
    _w, _v = np.linalg.eig(np.array([[0, -k], [k, -1 / 0.3 - _rate]], complex))
    _c = np.linalg.solve(_v, [1, 0])
    for _t in (0.2, 0.5, 1.0):
        _f.advance(_t, dt=0.0025)
        _a = (_f.fields()[0][1] * np.cos(k * _x)[:, None]).mean() * 2 / _size
        assert abs(_a - (_v[0] * _c * np.exp(_w * _t)).sum().real) < 1e-7


def test_navier_and_stokes():
    """The vortices of Taylor and Green in two dimensions: exp(-2 nu t); and what the heat tensor gives as tau goes to 0."""
    _f = Fluid(Settings(dimensions=2, grid=32, start="taylor-green", equation="newton", tau=0.02, heat=2.0), threads=2)
    _u = _f.fields()[0]
    _f.advance(1.0)
    assert np.abs(_f.fields()[0] - _u * np.exp(-2 * 0.04)).max() < 1e-9
    _apart = []
    for _tau in (0.02, 0.01, 0.005):
        _s = Settings(dimensions=2, grid=32, start="random", tau=_tau, heat=0.04 / _tau, bath=True)
        _two = [Fluid(dataclasses.replace(_s, equation=_e), threads=4) for _e in ("field", "newton")]
        for _g in _two:
            _g.advance(0.5)
        _a, _b = (_g.fields()[0] for _g in _two)
        _apart.append(np.sqrt(((_a - _b) ** 2).mean()))
    assert _apart[0] / _apart[1] > 1.7 and _apart[1] / _apart[2] > 1.7
