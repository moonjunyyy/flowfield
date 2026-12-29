"""Specks that go with the fluid, and the short trails they leave, so that the eye sees where it flows."""
import numpy as np

from .scene import SIDE

KEPT = 7                                        # places of a trail


class Tracers:
    def __init__(self, count=900, seed=0):
        self._random = np.random.default_rng(seed)
        self._trail = np.repeat(self._random.uniform(0, SIDE, (1, count, 2)), KEPT, 0)
        self._age = self._random.uniform(0, 1, count)

    def move(self, velocity, solid, time):
        """velocity: [2][x][y] of the plane; solid: [x][y] or None; over a time."""
        _here = self._trail[-1]
        _half = _here + 0.5 * time * self._at(velocity, _here)
        _next = _here + time * self._at(velocity, _half)
        self._trail = np.concatenate([self._trail[1:], _next[None]])
        self._age += self._random.uniform(0, 0.03, len(self._age))
        _over = self._age > 1
        if solid is not None:
            _over |= self._at(solid[None], _next)[:, 0] > 0.4
        self._trail[:, _over] = self._random.uniform(0, SIDE, (int(_over.sum()), 2))
        self._age[_over] = 0
        _turns = np.floor(self._trail[-1] / SIDE) * SIDE        # whole trails go round together
        self._trail -= _turns

    def segments(self):
        """x, y, x, y, how dark."""
        _a, _b = self._trail[:-1], self._trail[1:]
        _dark = np.broadcast_to((np.arange(1, KEPT) / (KEPT - 1) * 0.75)[:, None, None], (*_a.shape[:2], 1))
        return np.concatenate([_a, _b, _dark], -1).reshape(-1, 5)

    @staticmethod
    def _at(fields, places):
        _n = fields.shape[1]
        _p = places / SIDE * _n
        _i = np.floor(_p).astype(int)
        _f = _p - _i
        _x, _y = _i[:, 0], _i[:, 1]
        _all = 0
        for _dx, _wx in ((0, 1 - _f[:, 0]), (1, _f[:, 0])):
            for _dy, _wy in ((0, 1 - _f[:, 1]), (1, _f[:, 1])):
                _all = _all + fields[:, (_x + _dx) % _n, (_y + _dy) % _n] * (_wx * _wy)
        return _all.T
