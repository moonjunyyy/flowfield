"""The fluid: its settings, how it begins, and the arrays it is in."""
import dataclasses
import os

import numpy as np
from m00nny_utils.util import devices
from m00nny_utils.util.params import param
from m00nny_utils.util.words import say

from .grains import TOUCH, Grains
from .native import native
from .scene import SIDE, along

SHUT = 100.0                                    # a gas presses into a wall that yields, so its walls hold so many times faster
PAIRS = {2: ((0, 0), (1, 1), (0, 1)), 3: ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))}


@dataclasses.dataclass
class Settings:
    dimensions: int = param(2, choices=(2, 3), help="Of the box and of the velocities")
    grid: int = param(128, choices=(16, 24, 32, 40, 48, 64, 72, 80, 96, 120, 128, 160, 192, 256, 384, 512), help="Cells along a side of the box, 2 pi long, where all have the same room; and the places at which the fluid is looked at")
    equation: str = param("field", choices=("field", "newton"), help="field: velocity and heat tensor; newton: Navier-Stokes of the viscosity heat * tau")
    gas: bool = param(True, help="The density moves: each place keeps an amount of the fluid, and that amount presses as density * Theta and carries sound; without it the density is kept at 1")
    by: str = param("cells", choices=("cells", "grid"), help="cells: the gas as Gaussians of the same amount, whose mean velocity is u and whose variance is the heat; grid: what goes over the faces of places that stand still")
    lean: bool = param(True, help="Cells are dealt out by the velocity as well as by the place, so that they lie flat where it changes")
    inner: int = param(0, choices=(0, 1, 2, 3, 4, 5), help="Directions of heat within a molecule; sound runs at sqrt((1 + 2 / (dimensions + inner)) heat), air has 5 in all")
    order: int = param(2, choices=(2, 3, 4), help="The last cumulant of the velocities that is followed: 2 Theta, 3 the flow of heat too, 4 one more; D stands for what is beyond")
    start: str = param("layers", choices=("layers", "random", "taylor-green", "still"), help="The velocity at the beginning; its mean square is 1")
    tau: float = param(0.05, low=0.001, high=10.0, help="Time in which the heat tensor becomes round")
    heat: float = param(1.0, low=0.01, high=100.0, help="The heat (variance of the velocities along a line) at the beginning")
    bath: bool = param(False, help="The heat is held at its value from outside; else it stays in the fluid and the energy is kept")
    cut: bool = param(True, help="The jet above the second order takes away what it would (D); without it the end of the cut throws it back")
    close: float = param(3e-3, low=1e-12, high=0.1, help="D is taken to about this share of its size")
    power: float = param(0.0, low=0.0, high=10.0, help="Energy given to the widest motions in a unit of time")
    seed: int = param(1, low=0, high=10**6, help="Of the random start")


def workers():
    return int(os.environ.get("FLOWFIELD_WORKERS", 0)) or max(1, (os.cpu_count() or 1) // 4)


class Fluid:
    """u: [i][places], gradient: [i][j][places] = d_j u_i, theta: [i][j][places]; the first of the places' axes is x_0."""

    def __init__(self, settings, u=None, theta=None, threads=None, scene=None):
        """scene: what stands in the box, and how it begins where u or theta are not given (scene.Scene)."""
        self.settings, self.time, self.scene, self.solid = settings, 0.0, scene, None
        # a thread for so many places: with fewer they wait for each other longer than they work
        self._threads = threads or min(workers(), max(1, settings.grid**settings.dimensions // (512 if self.cells else 8192)))
        self._shape = (settings.grid,) * settings.dimensions
        self.places = np.meshgrid(*(np.arange(settings.grid) * SIDE / settings.grid,) * settings.dimensions, indexing="ij")
        self.grains = None
        self._make()
        self._sow()
        if scene is not None:
            _heat = scene.heat(self.places) if theta is None else None
            if _heat is not None:
                theta = np.eye(settings.dimensions)[(...,) + (None,) * settings.dimensions] * _heat
            if u is None:
                u = scene.begin(self.places, lambda _start: begin(settings, _start))
                if self.solid is not None:
                    u = u * (1 - self.solid)
        self.set(begin(settings) if u is None else u, theta)
        if self.grains is not None:             # they begin with the fluid that they are in
            self.grains.going = self.grains._of(self.grains._gather(self.fields()[0], self.grains.beads()).T) / self.grains.beads_of[:, None]

    def _sow(self):
        """The grains that the scene asks for; those that it asked for before stay as they are."""
        _kinds = self.scene.grains if self.scene is not None else ()
        if self.grains is None or self.grains.made != tuple(_kinds):
            self.grains = Grains(_kinds, self.settings.dimensions, SIDE, self.solid, self.settings.seed) if _kinds else None

    @property
    def cells(self):
        """Whether it is made of Gaussian cells: those have a mean and a variance, so what has no variance, or more than that, is on the grid."""
        _s = self.settings
        return _s.gas and _s.by == "cells" and _s.equation == "field" and _s.order == 2

    @property
    def viscosity(self):
        """What a slow, wide motion of the fluid meets: heat times tau."""
        return self.settings.heat * self.settings.tau

    def _make(self, lay=True):
        """lay: about what is solid; else it carries on with the cells of the one before."""
        _s = self.settings
        _law = (_s.dimensions, _s.grid, _s.order, _s.tau, _s.heat, _s.power, 2.5, _s.close, _s.bath, _s.cut, _s.equation == "newton")
        _solver, self.on = self._where()
        if _s.gas:
            self._flow = devices.run(_solver, self.on, lambda _on: (native.Cells if self.cells else native.Gas)(*_law, _s.inner, self._threads, _on.device, _on.single))
        else:
            self._flow = native.Flow(*_law, self._threads)
        if self.cells and lay:
            self._lay()
        if lay or not self.cells:
            self._hold()

    def _where(self):
        """The solver, and where it works: on a card in 32-bit numbers, which each is known to be right with (tests/test_card.py)."""
        _s = self.settings
        _size = _s.grid**_s.dimensions
        if self.cells:                          # one in space is as much work as some 25 in the plane
            _of = say("Gaussian cells", "가우시안 셀"), _size * (25 if _s.dimensions == 3 else 1), 60_000
        else:
            _of = (say("the gas on the grid", "격자 위의 기체"), _size, 60_000) if _s.gas else (say("the fluid that keeps its density", "밀도가 그대로인 유체"), _size, 0)
        return _of[0], devices.choose(*_of, able=("single", "double") if _s.gas else (), usual="single" if _s.gas else "double", cpu=("double",))

    def settle(self):
        """Goes on elsewhere, if another device or other numbers have been chosen since (devices.want)."""
        if self._where()[1] != self.on:
            self.follow(self.settings, self.scene)

    def _lay(self):
        """Tells the cells what throws them back: what stands still as one, and each thing that moves for itself."""
        _s, _d = self.settings, self.settings.dimensions
        _walls = [_i for _i in self.scene.items if _i.kind == "wall"] if self.scene is not None else []
        _bodies = {}
        for _item in _walls:
            _key = _item.line if self.scene.goes(_item) else ("still", _item.given.get("heat"))
            _bodies.setdefault(_key, []).append(_item)
        self._bodies, self._laid = list(_bodies.values()), self.time
        self._open()                            # first: how far in a place lies depends on where the box ends
        if not _walls:
            return
        _fine = max(1, min(4 if _d == 2 else 2, (1536 if _d == 2 else 160) // _s.grid))
        _many = _s.grid * _fine
        _places, _solid = np.meshgrid(*(np.arange(_many) * SIDE / _many,) * _d, indexing="ij"), np.zeros((len(self._bodies), *(_many,) * _d))
        for _k, _items in enumerate(self._bodies):
            for _item in _items:
                _solid[_k][self.scene._inside(_item, list(_places), self.time)] = 1
        self._flow.walls(_solid.ravel(), len(self._bodies), _fine)

    def _open(self):
        self._flow.lean(self.settings.lean)
        self._flow.sides(np.array([] if self.scene is None else self.scene.outside(self.settings.heat), float).ravel())

    def where(self):
        """The middles of the cells [d][each], and the variances of their places [i][j][each]."""
        _d = self.settings.dimensions
        _x, _s = (np.frombuffer(_a) for _a in self._flow.places())
        _s, _all = _s.reshape(-1, len(PAIRS[_d])).T, np.empty((_d, _d, len(_x) // _d))
        for _k, (_i, _j) in enumerate(PAIRS[_d]):
            _all[_i, _j] = _all[_j, _i] = _s[_k]
        return _x.reshape(-1, _d).T, _all

    def _go_with(self):
        """Where the bodies are now, and how they go on."""
        _d, _poses = self.settings.dimensions, []
        for _items in self._bodies:
            _item = _items[0]
            _far = [0.0] * (_d - 2)
            if self.scene.goes(_item):
                _m = np.mod(self.scene.middle(_item), SIDE)     # where it is in the box: what it turns about is there too
                _was, _is = ([self.scene.placed(_item, _p, _t) for _p in (_m, (_m[0] + 1, _m[1]))] for _t in (self._laid, self.time))
                _angle = np.arctan2(*(_is[1] - _is[0])[::-1]) - np.arctan2(*(_was[1] - _was[0])[::-1])
                _goes = lambda _x: self.scene._moved(_item, [np.full((1,) * _d, _v) for _v in (*_x, *_far)], self.time).ravel()      # noqa: B023, E731
                _v = _goes(_is[0])
                _spin = _goes(_is[0] + [0.01, 0])[1] - _v[1]
                _slides = np.array(along(_item.given.get("sliding", ()), _d))
                _poses += [*_was[0], *_far, *_is[0], *_far, _angle, *(_v - _slides), _spin / 0.01, *_slides]
            else:
                _poses += [0.0] * (4 * _d + 2)
            _poses.append(_item.given.get("heat", np.nan))
        if _poses:
            self._flow.bodies(np.array(_poses, float))

    def _hold(self):
        """Tells the flow what stands in it now."""
        if self.cells:
            self._go_with()
            self._open()
        _all = self.scene and self.scene.holds(self.places, self.settings.heat, self.time)
        if _all is None:
            self.solid = self._pull = None
            self._flow.hold(*(None,) * (4 if self.settings.gas else 3))
            return
        _rate, _velocity, _heat, self.solid, _dense = _all
        _given, self._pull = [_rate, _velocity, _heat], (_rate, _velocity)
        if self.settings.gas:                   # a wall of a gas lets nothing through; what is outside has its density
            _given = [np.where(np.isnan(_dense), _rate * SHUT, _rate), _velocity, _heat, _dense]
            if self.cells:                      # what is solid has its own; here is what the fluid passes
                _given = [_a for _i, _a in enumerate(self.scene.holds(self.places, self.settings.heat, self.time, walls=False, sides=False)) if _i != 3]
        self._flow.hold(*(np.ascontiguousarray(_a, np.float64).ravel() for _a in _given))
        self._still = 0.5 * SIDE / self.settings.grid / max(np.abs(_velocity).max(), 1e-9) if self.scene.moves() else np.inf
        self._still = min(self._still, getattr(self.scene, "quick", lambda _t: np.inf)(self.time))      # what only begins to move is slow yet

    def follow(self, settings, scene=None):
        """Goes on from here with other settings, or with something else in the box; the grid stays."""
        if (settings.grid, settings.dimensions) != (self.settings.grid, self.settings.dimensions):
            raise ValueError("a fluid keeps its grid")
        _before, _cells = self._flow, self.cells
        _walls = lambda _s: [] if _s is None else [(_i.shape, _i.given) for _i in _s.items if _i.kind == "wall"]      # noqa: E731
        _same = str(_walls(self.scene)) == str(_walls(scene)) and (scene is None or scene is self.scene or not scene.moves())
        _old = [_i for _i in self.scene.items if _i.kind == "wall"] if self.scene is not None else []
        self.settings, self.scene = settings, scene
        _stay = _cells and self.cells and _same
        if _stay:                               # the bodies are those there were, of the lines of the new scene
            _of = dict(zip([_i.line for _i in _old], [_i for _i in scene.items if _i.kind == "wall"])) if scene is not None else {}
            self._bodies = [[_of[_i.line] for _i in _items] for _items in self._bodies]
        self._make(lay=not _stay)
        self._sow()
        if type(_before) is type(self._flow) and (_stay or not _cells):
            self._flow.carry(_before)
            if _stay:
                self._hold()
        else:                                   # from or to a gas, or to cells that lie otherwise
            _all = _before.get()
            self._set(_all[0] if len(_all) == 4 and settings.gas else None, _all[-3], _all[-1] if len(_all[-1]) else None)

    def set(self, u, theta=None, density=None):
        """density: of a gas, else 1."""
        if theta is not None:
            theta = [np.asarray(theta)[i, j] for i, j in PAIRS[self.settings.dimensions]]
        self._set(density, u, theta)

    def _set(self, density, u, theta):
        _density, _u, _theta = (None if _a is None else _a if isinstance(_a, bytearray) else np.ascontiguousarray(_a, np.float64).ravel() for _a in (density, u, theta))
        _density, _u, _theta = (np.frombuffer(_a) if isinstance(_a, bytearray) else _a for _a in (_density, _u, _theta))
        if self.settings.gas:
            self._flow.set(_density, _u, _theta)
        elif _density is not None:
            raise ValueError("only a gas has a density of its own")
        else:
            self._flow.set(_u, _theta)

    def advance(self, time, dt=None):
        """To `time`; dt: the longest step allowed, else what the fluid itself allows, asked again now and then."""
        while self.time < time - 1e-12:
            if self.grains is not None:
                _u, _slope, _ = self.fields()
                _fast = max(float(np.abs(_u).max()), float(np.abs(self.grains.going).max()), 1e-9)
                _part = min(time - self.time, TOUCH * SIDE / self.settings.grid / _fast)
                self.grains.advance(_part, _u, _slope, self.viscosity, self.solid, self.density() if self.settings.gas else None)
                if self.scene.moves():
                    self._hold()
                self._flow.kick(np.ascontiguousarray(self.grains.gave(self.settings.grid)).ravel())
                self._go(self.time + _part, dt)
            elif self.scene is not None and self.scene.moves():
                self._hold()                    # what moves is where it is now, and is moved again when it is half a place farther
                _next = min(time, self.time + self._still)
                self._go(_next, dt)
            else:
                self._go(time, dt)

    def _go(self, time, dt):
        while self.time < time - 1e-12:
            _left = time - self.time
            _step = min(dt or self._flow.longest_step(), _left)
            if not _step > 0 or not np.isfinite(_step):
                raise FloatingPointError(f"the fluid has no finite velocity any more at the time {self.time:.4g}")
            _count = max(1, int(np.ceil(_left / _step - 1e-9)))
            _step = _left / _count
            _now = min(_count, 4 if self.settings.gas else 20)       # a gas that is set off at once gets faster within a few steps
            self._flow.step(_step, _now)
            self.time = time if _now == _count else self.time + _now * _step
        if not np.isfinite(self._flow.measure()["motion"]):
            raise FloatingPointError(f"the fluid has no finite velocity any more at the time {self.time:.4g}")

    def fields(self):
        """u, gradient, theta (None for newton)."""
        _d = self.settings.dimensions
        _u, _l, _t = (np.frombuffer(_a) for _a in self._flow.get()[-3:])
        if self.cells and self.solid is not None:       # no fluid is in it
            _u = np.where(self.solid.ravel() > 0.99, self._pull[1].reshape(_d, -1), _u.reshape(_d, -1))
        return _u.reshape(_d, *self._shape), _l.reshape(_d, _d, *self._shape), self._full(_t)

    def density(self):
        if self.settings.gas:
            return np.frombuffer(self._flow.get()[0]).reshape(self._shape)
        return np.ones(self._shape)

    def pressure(self):
        """What presses on a place from every side: density * tr Theta / d of a gas; with the density kept, that and the p that keeps it."""
        _d, (_u, _, _t) = self.settings.dimensions, self.fields()
        _heat = np.einsum("ii...->...", _t) / _d if _t is not None else 0.0
        if self.settings.gas:
            return self.density() * _heat
        _k = np.stack(np.meshgrid(*(np.fft.fftfreq(self.settings.grid, 1 / self.settings.grid),) * (_d - 1), np.fft.rfftfreq(self.settings.grid, 1 / self.settings.grid), indexing="ij"))
        _sum = sum(_k[_i] * _k[_j] * np.fft.rfftn(_u[_i] * _u[_j] + (0 if _t is None else _t[_i, _j])) for _i in range(_d) for _j in range(_d))
        if self._pull is not None:              # div of the pull - r (u - v)
            _sum = _sum - 1j * sum(_k[_i] * np.fft.rfftn(self._pull[0] * (_u[_i] - self._pull[1][_i])) for _i in range(_d))
        _kk = (_k**2).sum(0)
        return np.fft.irfftn(-_sum / np.where(_kk > 0, _kk, np.inf), s=self._shape, axes=range(_d)) + _heat

    def push(self):
        """The momentum that a gas has given since the last time to what stands in it: over the time, the force on it."""
        if not self.settings.gas:
            raise ValueError("only a gas tells what it pushes")
        return np.array(self._flow.push())

    def change(self):
        """du/dt and dTheta/dt (None for newton)."""
        _u, _t = (np.frombuffer(_a) for _a in self._flow.change())
        return _u.reshape(self.settings.dimensions, *self._shape), self._full(_t)

    def measure(self):
        """Means over the box (motion |u|^2/2, warmth tr Theta/2, information log det Theta/2, exchange -Theta:grad u, strain
        S:S, spin w.w, broken) and the farthest values;
        turns: how often the operator in D was taken the last time. broken: the share of places where Theta is no variance any more."""
        _more = {} if self.grains is None else {"carried": self.grains.motion(), "aligned": self.grains.aligned() or 0.0}
        return {"time": self.time, **self._flow.measure(), **_more}

    def _full(self, theta):
        if not theta.size:
            return None
        _d = self.settings.dimensions
        _theta, _all = theta.reshape(-1, *self._shape), np.empty((_d, _d, *self._shape))
        for _s, (_i, _j) in enumerate(PAIRS[_d]):
            _all[_i, _j] = _all[_j, _i] = _theta[_s]
        return _all


def begin(settings, start=None):
    """The velocity at the beginning, of the mean square 1 (or none: still); start: else the settings'."""
    start = start or settings.start
    _n, _d = settings.grid, settings.dimensions
    _x = np.meshgrid(*(np.arange(_n) * 2 * np.pi / _n,) * _d, indexing="ij")
    _random = np.random.default_rng(settings.seed)
    if start == "still":
        return np.zeros((_d, *_x[0].shape))
    if start == "taylor-green":
        _u = [np.sin(_x[0]) * np.cos(_x[1]), -np.cos(_x[0]) * np.sin(_x[1])]
        if _d == 3:
            _u = [_a * np.cos(_x[2]) for _a in _u] + [np.zeros_like(_x[0])]
    elif start == "layers":            # two layers that slide on each other, a little uneven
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
