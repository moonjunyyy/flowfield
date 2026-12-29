"""Grains that the fluid carries: balls (dots, silica, gold) and rods (tubes), and what they do to it.

A grain has a mass, and the fluid drags it as Stokes says of a ball and as slender rods are dragged, more across than along; the same force acts
back on the fluid where the grain is. A rod turns as Jeffery found: with the spin of the fluid, and into its stretching. Grains do not overlap,
and do not go into walls. In a box of two dimensions a grain is a slice of itself: its times are those of the ball or the rod, its mass that of a
disc or a strip, for a unit of depth.
"""
import dataclasses
import math

import numpy as np

from .native import native

TOUCH = 0.2                                     # of a grid place, that a grain may move before it is looked for again


@dataclasses.dataclass(frozen=True)
class Kind:
    """count: so many; or share: of the box (its area or volume). size: across a ball; length and width of a rod. density: against the fluid's.
    shake: k T, the energy that the heat of the fluid shakes them with (against density 1); fall: how fast weight speeds up what is in no fluid."""
    shape: str = "ball"
    count: int = 0
    share: float = 0.0
    size: tuple = (0.1,)
    density: float = 2.0
    shake: float = 0.0
    fall: tuple = ()

    def content(self, dimensions):
        """The area or the volume of one."""
        if self.shape == "ball":
            return math.pi * self.size[0] ** 2 / 4 if dimensions == 2 else math.pi * self.size[0] ** 3 / 6
        return self.size[0] * self.size[1] if dimensions == 2 else self.size[0] * math.pi * self.size[1] ** 2 / 4


def times(kind, viscosity):
    """(along, across, turning): how soon a grain goes as the fluid does along its axis and across it, and its drag against turning by its mass."""
    if kind.shape == "ball":
        _t = kind.density * kind.size[0] ** 2 / 18 / viscosity
        return _t, _t, 10 / 3 * viscosity / kind.density
    _long, _wide = kind.size
    _p = max(_long / _wide, 2.0)                # Tirado and Garcia de la Torre 1979, of rods 2 .. 30 times as long as wide
    _mass = kind.density * math.pi * _wide**2 / 4 * _long
    _along = 2 * math.pi * viscosity * _long / (math.log(_p) - 0.207 + 0.980 / _p - 0.133 / _p**2)
    _across = 4 * math.pi * viscosity * _long / (math.log(_p) + 0.839 + 0.185 / _p + 0.233 / _p**2)
    _turning = math.pi * viscosity * _long**3 / 3 / (math.log(_p) - 0.662 + 0.917 / _p - 0.050 / _p**2)
    return _mass / _along, _mass / _across, _turning / _mass


class Grains:
    """at: [n][d] places in the box. going: [n][d] velocities. way: [n][d] the axis of a rod. kinds: of which kind each is, into `made`."""

    def __init__(self, kinds, dimensions, side, solid=None, seed=0):
        self.made, self.side, self.dimensions = tuple(kinds), side, dimensions
        _draw = self._draw = np.random.default_rng(seed)
        _many = [_k.count or max(1, round(_k.share * side**dimensions / _k.content(dimensions))) for _k in self.made]
        _n = sum(_many)
        self.kind = np.repeat(np.arange(len(_many)), _many)
        self.at, self.going = _draw.random((_n, dimensions)) * side, np.zeros((_n, dimensions))
        _w = _draw.standard_normal((_n, dimensions))
        self.way = _w / np.linalg.norm(_w, axis=1, keepdims=True)
        self._lay()
        self.crowded = self._sow(solid)

    def _sow(self, solid):
        """Each at a place drawn until it touches nothing, the longest first; what finds none is moved out of the others as well as it goes."""
        _draw, _d = self._draw, self.dimensions
        _of = np.split(np.arange(len(self.owner)), np.cumsum(self.beads_of)[:-1])       # the beads of a grain are one after another
        _reach = np.array([max(_k.size) for _k in self.made])[self.kind]
        _known, _wide, _left = np.zeros((0, _d)), np.zeros(0), 0
        for _g in np.argsort(-_reach, kind="stable"):
            _r = self.radius[_of[_g]]
            for _ in range(300):
                _at = _draw.random(_d) * self.side
                _w = _draw.standard_normal(_d)
                _w /= np.linalg.norm(_w)
                _b = (_at + self.along[_of[_g], None] * _w) % self.side
                if solid is not None and (self._gather(solid[None], _b)[0] > 0.2).any():
                    continue
                _far = _b[:, None] - _known[None]
                _far -= self.side * np.round(_far / self.side)
                if not ((_far**2).sum(-1) < (_r[:, None] + _wide) ** 2).any():
                    break
            else:
                _left += 1
            self.at[_g], self.way[_g] = _at, _w
            _known, _wide = np.concatenate([_known, _b]), np.append(_wide, _r)
        for _ in range(200 if _left else 1):
            if not self._apart(solid):
                break
        return _left

    def _lay(self):
        """The beads that a grain is made of: where along its axis, whose they are, how wide."""
        _along, _owner, _radius = [], [], []
        for _k, _kind in enumerate(self.made):
            _of = np.flatnonzero(self.kind == _k)
            if _kind.shape == "ball":
                _s, _r = np.zeros(1), _kind.size[0] / 2
            else:
                _r = _kind.size[1] / 2
                _s = np.linspace(-1, 1, max(3, math.ceil((_kind.size[0] - 2 * _r) / (1.8 * _r)) + 1)) * (_kind.size[0] / 2 - _r)
            _along.append(np.tile(_s, len(_of)))
            _owner.append(np.repeat(_of, len(_s)))
            _radius.append(np.full(len(_of) * len(_s), _r))
        self.along, self.owner, self.radius = np.concatenate(_along), np.concatenate(_owner).astype(np.int32), np.concatenate(_radius)
        self.beads_of = np.bincount(self.owner, minlength=len(self.at))
        self._spread = np.bincount(self.owner, self.along**2, minlength=len(self.at))        # sum of s^2
        _content = np.array([_k.density * _k.content(self.dimensions) for _k in self.made])
        self.mass = _content[self.kind]
        self._light = 1 / self.mass[self.owner]

    def __len__(self):
        return len(self.at)

    def beads(self):
        return (self.at[self.owner] + self.along[:, None] * self.way[self.owner]) % self.side

    def _of(self, each):
        """The sum over the beads of each grain."""
        return np.stack([np.bincount(self.owner, _e, minlength=len(self.at)) for _e in each.T], -1)

    def _gather(self, fields, places):
        _f = np.ascontiguousarray(fields, np.float64).reshape(-1, fields.shape[-1] ** self.dimensions)
        _out = np.empty((len(_f), len(places)))
        native.gather(_f, fields.shape[-1], self.side, np.ascontiguousarray(places), _out)
        return _out.reshape(*fields.shape[:-self.dimensions], len(places))

    def _into(self, solid):
        if solid is None:
            return np.zeros(len(self.at), bool)
        _in = self._gather(solid[None], self.beads())[0] > 0.5
        return np.bincount(self.owner, _in, minlength=len(self.at)) > 0

    def _apart(self, solid=None):
        """Moves what overlaps, and what is in a wall, out. How much of that there was."""
        _beads = self.beads()
        _move = np.empty_like(_beads)
        _some = native.apart(_beads, self.owner, self.radius, self._light, self.side, _move)
        if solid is not None:
            _s = self._gather(solid[None], _beads)[0]
            _in = np.flatnonzero(_s > 0.35)
            if len(_in):
                _h = self.side / solid.shape[-1]
                _slope = np.stack([(np.roll(solid, -1, _a) - np.roll(solid, 1, _a)) for _a in range(self.dimensions)])
                _g = self._gather(_slope, _beads[_in]).T
                _g /= np.maximum(np.linalg.norm(_g, axis=1, keepdims=True), 1e-9)
                _move[_in] -= _g * (_s[_in] - 0.35)[:, None] * 2 * _h
                _hit = np.unique(self.owner[_in])       # it does not go on into the wall
                _n = self._of(self._put(_in, _g, _beads.shape))[_hit]
                _n /= np.maximum(np.linalg.norm(_n, axis=1, keepdims=True), 1e-9)
                self.going[_hit] -= np.maximum((self.going[_hit] * _n).sum(1), 0)[:, None] * _n
                _some += len(_in)
        if _some:
            self.at = (self.at + self._of(_move) / np.maximum(1, np.bincount(self.owner, (_move**2).sum(1) > 0, minlength=len(self.at)))[:, None]) % self.side
            _rods = self._spread > 0
            _twist = self._of(self.along[:, None] * _move)
            self.way[_rods] += _twist[_rods] / self._spread[_rods, None]
            self.way /= np.linalg.norm(self.way, axis=1, keepdims=True)
        return _some

    @staticmethod
    def _put(at, values, shape):
        _all = np.zeros(shape)
        _all[at] = values
        return _all

    def advance(self, dt, u, gradient, viscosity, solid=None, density=None):
        """Carried for dt by a fluid of this velocity [d][places], gradient [i][j] = d_j u_i, viscosity (of density 1) and density [places] (None: 1).

        Where the grains weigh as much as the fluid round them, both go to what they have together, each by its share, however short the time of a
        grain is; what the fluid gets of it is kept in `given` (momentum of each bead, for gave())."""
        _d, _beads = self.dimensions, self.beads()
        _u = self._gather(u, _beads).T
        _mean = self._of(_u) / self.beads_of[:, None]
        _light = self.mass[self.owner] / self.beads_of[self.owner]
        _load = np.zeros((1, u.shape[-1] ** _d))        # grains to a unit of the fluid, as the beads meet it
        native.spread(np.ascontiguousarray(_light[None]) / (self.side / u.shape[-1]) ** _d, u.shape[-1], self.side, _beads, _load)
        if density is not None:
            _load /= density.ravel()
        _load = self._gather(_load.reshape(1, *u.shape[1:]), _beads)[0]
        _heavy = np.bincount(self.owner, _load, minlength=len(self.at)) / self.beads_of
        self.given, _moved = np.zeros_like(_beads), np.zeros_like(self.at)
        _rods = self._spread > 0
        _s = np.zeros_like(self.way)            # how the fluid goes round the middle of a rod
        _s[_rods] = self._of(self.along[:, None] * _u)[_rods] / self._spread[_rods, None]
        for _k, _kind in enumerate(self.made):
            _in = self.kind == _k
            _t1, _t2, _turn = times(_kind, viscosity)
            _n, _m = int(_in.sum()), self.mass[_in][0]
            _pull = np.zeros(_d)
            _pull[:len(_kind.fall)] = _kind.fall[:_d]
            _pull *= 1 - 1 / _kind.density      # what the fluid bears of it
            _go, _w, _more = self.going[_in], self.way[_in], 1 + _heavy[_in, None]
            _both = (_mean[_in] + _heavy[_in, None] * _go) / _more      # what the two have together
            _new, _drag = np.zeros_like(_go), np.zeros_like(_go)
            for _t, _part in ((_t1, lambda _a: (_a * _w).sum(1, keepdims=True) * _w), (_t2, lambda _a: _a - (_a * _w).sum(1, keepdims=True) * _w)):      # noqa: B023
                _soon = _t / _more
                _keep, _alone = np.exp(-dt / _soon), math.exp(-dt / _t)
                _lag, _g = _part(_go - _both), _part(np.broadcast_to(_pull, _go.shape))
                _new += _part(_both) + _lag * _keep + _g * _t * (1 - _alone)
                _drag += _lag * (_keep - 1) - _g * (dt - _t * (1 - _alone))
                _moved[_in] += _part(_both) * dt + _lag * _soon * (1 - _keep) + _g * _t * (dt - _t * (1 - _alone))
                if _kind.shake:                 # Ornstein and Uhlenbeck's, of the velocity and of the way together
                    _a, _b = (_part(self._draw.standard_normal((_n, _d))) for _ in range(2))
                    _vv, _xv = 1 - _alone**2, _t * (1 - _alone) ** 2
                    _xx = _t**2 * (2 * dt / _t - 3 + 4 * _alone - _alone**2)
                    _size = math.sqrt(_kind.shake / _m)
                    _new += _size * math.sqrt(_vv) * _a
                    _moved[_in] += _size * (_xv / math.sqrt(_vv) * _a + math.sqrt(max(_xx - _xv**2 / _vv, 0.0)) * _b)
            self.going[_in] = _new
            _of = np.flatnonzero(_in[self.owner])
            self.given[_of] -= (_m * _drag / self.beads_of[_in, None])[np.searchsorted(np.flatnonzero(_in), self.owner[_of])]
            if _kind.shape == "rod":            # turned by what the fluid does along it, and by the little that its width adds
                _ratio = _kind.size[0] / _kind.size[1]
                _flat = 1 / (_ratio**2 + 1)     # (1 - Bretherton's number) / 2
                _g = self._gather(gradient, self.at[_in])
                _dw = (1 - _flat) * _s[_in] - _flat * np.einsum("jin,nj->ni", _g, _w)
                _dw -= (_dw * _w).sum(1, keepdims=True) * _w
                _next = _w + dt * _dw
                if _kind.shake:
                    _b = self._draw.standard_normal((_n, _d))
                    _next += (_b - (_b * _w).sum(1, keepdims=True) * _w) * math.sqrt(2 * dt * _kind.shake / (_turn * _m))
                # it does not bend or stretch, so it holds the fluid back along its length
                _o = self.owner[_of]
                _ww, _round = self.way[_o], np.zeros_like(self.way)
                _round[_in] = _dw
                _slip = self.along[_of, None] * _round[_o] - (_u[_of] - _mean[_o])
                _on = (_slip * _ww).sum(1, keepdims=True) * _ww
                _more = 1 + _load[_of, None]
                self.given[_of] += _light[_of, None] / _more * (_on * (1 - np.exp(-dt * _more / _t1)) + (_slip - _on) * (1 - np.exp(-dt * _more / _t2)))
                self.way[_in] = _next / np.linalg.norm(_next, axis=1, keepdims=True)
        self._met = _beads
        self.at = (self.at + _moved) % self.side
        self.crowded = self._apart(solid)

    def gave(self, grid):
        """[d][places]: what the last advance() gave to the fluid, momentum for a unit of the box."""
        _all = np.zeros((self.dimensions, grid**self.dimensions))
        native.spread(np.ascontiguousarray(self.given.T / (self.side / grid) ** self.dimensions), grid, self.side, self._met, _all)
        return _all.reshape(self.dimensions, *(grid,) * self.dimensions)

    def share(self, grid):
        """[places]: how much of each place is grains."""
        _content = np.array([_k.content(self.dimensions) for _k in self.made])[self.kind[self.owner]] / self.beads_of[self.owner]
        _all = np.zeros((1, grid**self.dimensions))
        native.spread(np.ascontiguousarray(_content[None]) / (self.side / grid) ** self.dimensions, grid, self.side, self.beads(), _all)
        return _all.reshape((grid,) * self.dimensions)

    def aligned(self):
        """How much the rods lie one way, 0 .. 1 (the largest value of their order tensor), or None."""
        _w = self.way[self._spread > 0]
        if not len(_w):
            return None
        _d = self.dimensions
        return float((_d * np.linalg.eigvalsh(_w.T @ _w / len(_w))[-1] - 1) / (_d - 1))

    def motion(self):
        """Of the grains, for a unit of the box."""
        return float(0.5 * (self.mass * (self.going**2).sum(1)).sum() / self.side**self.dimensions)

    def lines(self, across=None):
        """[n][5] x0, y0, x1, y1, how dark: them, seen from the third axis; across: only what is near this height of it."""
        _all = []
        _near = np.ones(len(self.at), bool) if self.dimensions == 2 or across is None else np.abs((self.at[:, 2] - across + self.side / 2) % self.side - self.side / 2) < 0.05 * self.side
        for _k, _kind in enumerate(self.made):
            _in = np.flatnonzero((self.kind == _k) & _near)
            _p = self.at[_in, :2]
            if _kind.shape == "ball":
                _a = np.linspace(0, 2 * np.pi, 9 if _kind.size[0] < 0.15 else 17)
                _c = _p[:, None] + _kind.size[0] / 2 * np.stack([np.cos(_a), np.sin(_a)], -1)
                _all.append(np.concatenate([_c[:, :-1].reshape(-1, 2), _c[:, 1:].reshape(-1, 2)], -1))
            else:
                _h = _kind.size[0] / 2 * self.way[_in, :2]
                _all.append(np.concatenate([_p - _h, _p + _h], -1))
        _all = np.concatenate(_all) if _all else np.zeros((0, 4))
        return np.concatenate([_all, np.full((len(_all), 1), 0.85)], -1)
