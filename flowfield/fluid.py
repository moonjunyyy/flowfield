"""The fluid: its settings, how it begins, and the arrays it is in."""
import dataclasses
import os

import numpy as np
from m00nny_utils.util.params import param

from .native import native

PAIRS = {2: ((0, 0), (1, 1), (0, 1)), 3: ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))}


@dataclasses.dataclass
class Settings:
    dimensions: int = param(2, choices=(2, 3), help="Of the box and of the velocities")
    grid: int = param(128, choices=(16, 24, 32, 40, 48, 64, 72, 80, 96, 120, 128, 160, 192, 256, 384, 512), help="Places along a side of the box, 2 pi long")
    equation: str = param("field", choices=("field", "newton"), help="field: velocity and heat tensor; newton: Navier-Stokes of the viscosity heat * tau")
    start: str = param("layers", choices=("layers", "random", "taylor-green"), help="The velocity at the beginning; its mean square is 1")
    tau: float = param(0.05, low=0.001, high=10.0, help="Time in which the heat tensor becomes round")
    heat: float = param(1.0, low=0.01, high=100.0, help="The heat (variance of the velocities along a line) at the beginning")
    bath: bool = param(False, help="The heat is held at its value from outside; else it stays in the fluid and the energy is kept")
    cut: bool = param(True, help="The jet above the second order takes away what it would (D); without it the end of the cut throws it back")
    close: float = param(1e-4, low=1e-12, high=0.1, help="D is taken to about this share of its size")
    power: float = param(0.0, low=0.0, high=10.0, help="Energy given to the widest motions in a unit of time")
    seed: int = param(1, low=0, high=10**6, help="Of the random start")


def workers():
    return int(os.environ.get("FLOWFIELD_WORKERS", 0)) or max(1, (os.cpu_count() or 1) // 4)


class Fluid:
    """u: [i][places], gradient: [i][j][places] = d_j u_i, theta: [i][j][places]; the first of the places' axes is x_0."""

    def __init__(self, settings, u=None, theta=None, threads=None):
        self.settings, self.time = settings, 0.0
        self._shape = (settings.grid,) * settings.dimensions
        self._flow = native.Flow(settings.dimensions, settings.grid, settings.tau, settings.heat, settings.power, 2.5, settings.close,
                                 settings.bath, settings.cut, settings.equation == "newton", threads or workers())
        self.set(begin(settings) if u is None else u, theta)

    def set(self, u, theta=None):
        if theta is not None:
            theta = np.ascontiguousarray([np.asarray(theta)[i, j] for i, j in PAIRS[self.settings.dimensions]], np.float64).ravel()
        self._flow.set(np.ascontiguousarray(u, np.float64).ravel(), theta)

    def advance(self, time, dt=None):
        """To `time`; dt: the longest step allowed, else what the fluid itself allows, asked again now and then."""
        while self.time < time - 1e-12:
            _left = time - self.time
            _step = min(dt or self._flow.longest_step(), _left)
            if not _step > 0 or not np.isfinite(_step):
                raise FloatingPointError(f"the fluid has no finite velocity any more at the time {self.time:.4g}")
            _count = max(1, int(np.ceil(_left / _step - 1e-9)))
            _step = _left / _count
            _now = min(_count, 20)
            self._flow.step(_step, _now)
            self.time = time if _now == _count else self.time + _now * _step
        if not np.isfinite(self._flow.measure()["motion"]):
            raise FloatingPointError(f"the fluid has no finite velocity any more at the time {self.time:.4g}")

    def fields(self):
        """u, gradient, theta (None for newton)."""
        _d = self.settings.dimensions
        _u, _l, _t = (np.frombuffer(_a) for _a in self._flow.get())
        return _u.reshape(_d, *self._shape), _l.reshape(_d, _d, *self._shape), self._full(_t)

    def change(self):
        """du/dt and dTheta/dt (None for newton)."""
        _u, _t = (np.frombuffer(_a) for _a in self._flow.change())
        return _u.reshape(self.settings.dimensions, *self._shape), self._full(_t)

    def measure(self):
        """Means over the box (motion |u|^2/2, warmth tr Theta/2, information log det Theta/2, exchange -Theta:grad u, strain
        S:S, spin w.w, broken) and the farthest values;
        turns: how often the operator in D was taken the last time. broken: the share of places where Theta is no variance any more."""
        return {"time": self.time, **self._flow.measure()}

    def _full(self, theta):
        if not theta.size:
            return None
        _d = self.settings.dimensions
        _theta, _all = theta.reshape(-1, *self._shape), np.empty((_d, _d, *self._shape))
        for _s, (_i, _j) in enumerate(PAIRS[_d]):
            _all[_i, _j] = _all[_j, _i] = _theta[_s]
        return _all


def begin(settings):
    """The velocity at the beginning, of the mean square 1."""
    _n, _d = settings.grid, settings.dimensions
    _x = np.meshgrid(*(np.arange(_n) * 2 * np.pi / _n,) * _d, indexing="ij")
    _random = np.random.default_rng(settings.seed)
    if settings.start == "taylor-green":
        _u = [np.sin(_x[0]) * np.cos(_x[1]), -np.cos(_x[0]) * np.sin(_x[1])]
        if _d == 3:
            _u = [_a * np.cos(_x[2]) for _a in _u] + [np.zeros_like(_x[0])]
    elif settings.start == "layers":            # two layers that slide on each other, a little uneven
        _width = 0.2
        _u = [np.where(_x[1] < np.pi, np.tanh((_x[1] - np.pi / 2) / _width), np.tanh((3 * np.pi / 2 - _x[1]) / _width)),
              0.05 * sum(np.sin(_k * _x[0] + _p) for _k, _p in zip((1, 2, 3), _random.uniform(0, 2 * np.pi, 3)))]
        if _d == 3:
            _u += [0.05 * sum(np.sin(_k * _x[0] + _q * _x[2] + _p) for _k, _q, _p in zip((1, 2, 1), (1, 1, 2), _random.uniform(0, 2 * np.pi, 3)))]
    else:
        _k = np.meshgrid(*(np.fft.fftfreq(_n, 1 / _n),) * (_d - 1), np.fft.rfftfreq(_n, 1 / _n), indexing="ij")
        _kk = sum(_a**2 for _a in _k)
        _u = [np.fft.irfftn(np.fft.rfftn(_random.normal(size=(_n,) * _d)) * np.sqrt(_kk) ** (3 - _d) * np.sqrt(_kk) * np.exp(-_kk / 4),
                            s=(_n,) * _d, axes=range(_d)) for _ in range(_d)]
        _v = [np.fft.rfftn(_a) for _a in _u]    # without divergence, so that the mean square is of what is left
        _along = sum(_a * _b for _a, _b in zip(_k, _v)) / np.where(_kk > 0, _kk, 1)
        _u = [np.fft.irfftn(_b - _a * _along, s=(_n,) * _d, axes=range(_d)) for _a, _b in zip(_k, _v)]
    _u = np.stack(_u)
    return _u / np.sqrt((_u**2).sum(0).mean())
