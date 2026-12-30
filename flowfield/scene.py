"""What stands in the box and how it begins, as a text of a line each (readme.md has the words):

    wind 1 0
    wall circle at 2 3.1 size 0.8
    wall picture "wing.png" at 50% 50% size 2 turn -8
    heat 2 circle at 4 3 size 0.5
    u = sin(x) * cos(y)

The shapes and how a line is read are m00nny_utils.simulator's; here is what they do to a fluid.
"""
import math

import numpy as np
from m00nny_utils.simulator.scene import Item, SceneError, along
from m00nny_utils.simulator.scene import Scene as Shapes
from m00nny_utils.util.words import say

from .grains import Kind

SIDE = 2 * math.pi                              # of the box
STIFF = 100.0                                   # the rate at which a wall holds the fluid
BLOWN = 40.0                                    # and a wind, over the band it is blown in
BAND = 0.1                                      # of the box
STARTS = ("still", "layers", "random", "taylor-green")


class Scene(Shapes):
    """items: wall, flow (held at a velocity), heat (held at a heat), wind, open (a side beyond which there is a gas at rest or in a wind: axis, low, dense, warm)."""
    LOW, SIDE, PERIODIC = 0.0, SIDE, True
    SHAPED, FORMULAS, LINES = ("wall", "flow", "heat"), ("u", "v", "w", "heat"), "wind, start, grains"
    WORDS = {"moving": 3, "sliding": 3, "turning": 1, "heat": 1}
    start = None
    grains = ()

    # ── reading ──

    def lead(self, item, numbers):
        if item.kind == "flow":
            if not 1 <= len(numbers) <= 3:
                raise SceneError(say("a flow has a velocity: flow 1 0 circle at 2 3 size 1", "flow 에는 속도가 있어야 합니다: flow 1 0 circle at 2 3 size 1"))
        elif item.kind == "heat":
            if len(numbers) != 1 or numbers[0] <= 0:
                raise SceneError(say("a heat above 0 comes first: heat 2 circle at 2 3 size 1", "0보다 큰 열을 먼저 씁니다: heat 2 circle at 2 3 size 1"))
        else:
            super().lead(item, numbers)
        item.lead = tuple(numbers)

    def other(self, head, rest, number):
        if head == "wind":
            _v = [self._number(_w) for _w in rest]
            if not 1 <= len(_v) <= 3 or not any(_v):
                raise SceneError(say("a wind has a velocity: wind 1 0", "바람에는 속도가 있어야 합니다: wind 1 0"))
            self.items.append(Item("wind", line=number, lead=tuple(_v)))
        elif head == "start":
            if len(rest) != 1 or rest[0] not in STARTS:
                raise SceneError(say("start is one of ", "start 다음은 이 중 하나입니다: ") + ", ".join(STARTS))
            self.start = rest[0]
        elif head == "grains":
            self.grains = (*self.grains, self._grains(rest))
        return head in ("wind", "start", "grains")

    def _grains(self, words):
        """grains 200 ball size 0.1 density 2 | grains 3% rod size 0.6 0.04 shake 0.001 fall 0 -1"""
        _how = say("grains 200 ball size 0.1 density 2, or grains 3% rod size 0.6 0.04", "grains 200 ball size 0.1 density 2, 또는 grains 3% rod size 0.6 0.04")
        if len(words) < 4 or words[1] not in ("ball", "rod"):
            raise SceneError(_how)
        _given, _name = {}, None
        for _w in words[2:]:
            if _w in ("size", "density", "shake", "fall"):
                _name = _w
                _given[_name] = []
            elif _name is None:
                raise SceneError(_how)
            else:
                _given[_name].append(self._number(_w))
        _part, _shape = words[0].endswith("%"), words[1]
        _much = self._number(words[0][:-1] if _part else words[0])
        if _much <= 0 or len(_given.get("size", ())) != (1 if _shape == "ball" else 2) or any(len(_v) != 1 for _n, _v in _given.items() if _n in ("density", "shake")):
            raise SceneError(_how)
        if min(_given["size"]) <= 0 or _given.get("density", [2])[0] <= 0 or _given.get("shake", [0])[0] < 0 or (_shape == "rod" and _given["size"][0] < 2 * _given["size"][1]):
            raise SceneError(say("a size and a density are above 0, and a rod is at least twice as long as wide", "크기와 밀도는 0보다 크고, 막대의 길이는 굵기의 두 배 이상입니다"))
        if _part and _much > 40:
            raise SceneError(say("grains fill 40% at most", "입자는 40% 까지입니다"))
        return Kind(_shape, 0 if _part else round(_much), _much / 100 if _part else 0.0, tuple(_given["size"]), _given.get("density", [2.0])[0], _given.get("shake", [0.0])[0], tuple(_given.get("fall", ())))

    # ── what it makes ──

    def begin(self, places, usual):
        """The velocity at the beginning; places: x, y(, z); usual(start): one of STARTS."""
        _d = len(places)
        _u = np.zeros((_d, *places[0].shape))
        if any(_n in self.formulas for _n in "uvw"):
            for _i, _n in enumerate("uvw"[:_d]):
                if _n in self.formulas:
                    _u[_i] = self.formulas[_n](places)
        elif self.start != "still" and (self.start or not (self.items or self.grains)):
            _u += usual(self.start)
        for _item in self.items:
            if _item.kind == "wind":
                _u += np.array(along(_item.lead, _d))[(...,) + (None,) * _d]
        return _u

    def heat(self, places):
        """The heat at the beginning where a line gives it (heat = ..), or None."""
        if "heat" not in self.formulas:
            return None
        _h = self.formulas["heat"](places)
        if not (_h > 0).all():
            raise SceneError(say("heat = ..: a heat is above 0 everywhere", "heat = ..: 열은 어디서나 0보다 커야 합니다"))
        return _h

    def holds(self, places, heat, time=0.0, walls=True, sides=True):
        """walls: those too, else only what the fluid passes; sides: what is at the sides of the box too. rate, velocity, heat (not a number where it is kept) what is solid (0 .. 1) and the density where the box is open (else not a number), of the lines at this time; None: nothing."""
        if not self.items:
            return None
        _d, _shape = len(places), places[0].shape
        _rate, _velocity, _heat, _solid, _dense = np.zeros(_shape), np.zeros((_d, *_shape)), np.full(_shape, np.nan), np.zeros(_shape), np.full(_shape, np.nan)
        for _item in self.items:
            if _item.kind == "wall" and not walls or _item.kind in ("wind", "open") and not sides:
                continue
            _outside = np.nan
            if _item.kind in ("wind", "open"):  # what comes near this side becomes as it is outside
                _v = along(_item.lead, _d)
                _axis = _item.given["axis"] if _item.kind == "open" else int(np.argmax(np.abs(_v)))
                _low = _item.given["low"] if _item.kind == "open" else _v[_axis] > 0
                _x = places[_axis] / SIDE
                _x = (_x if _low else (_item.given.get("end", 1.0) - _x) % 1) / BAND
                _shape_ = np.cos(np.pi / 2 * np.clip(_x, 0, 1)) if _item.kind == "open" else np.sin(np.pi * np.clip(_x, 0, 1))
                _part, _pull, _moved = np.where(_x < 1, _shape_ ** 2, 0), BLOWN, np.array(_v)[(...,) + (None,) * _d]
                _held, _outside = heat * _item.given.get("warm", 1.0), _item.given.get("dense", 1.0)
            else:
                _part = self.share(_item, places, time)
                _pull = STIFF
                _moved = self._moved(_item, places, time)
                _held = _item.lead[0] if _item.kind == "heat" else _item.given.get("heat", np.nan)
                if _item.kind == "wall":
                    _solid = np.maximum(_solid, _part)
                elif _item.kind == "heat":      # heat alone: the fluid passes, so it is held softly
                    _pull = BLOWN
            _here = _part * _pull
            _over = _here > _rate
            _rate = np.where(_over, _here, _rate)
            _velocity = np.where(_over, _moved, _velocity)
            _heat = np.where(_over, _held, _heat)
            _dense = np.where(_over, _outside, _dense)
        return _rate, _velocity, _heat, _solid, _dense

    def outside(self, heat):
        """What is open of the sides of the box, 11 numbers each (csrc/cells.h, sides). A wind blows through the box, so it opens the two sides that it
        goes through, where nothing is said of those."""
        _all = []
        for _item in self.items:
            if _item.kind == "open":
                _g = _item.given
                _from, _to = _g.get("span", (0.0, 1.0))
                _all.append((_g["axis"], not _g["low"], 0.0 if _g["low"] else _g.get("end", 1.0) * SIDE, _from * SIDE, _to * SIDE, *along(_item.lead, 3), heat * _g.get("warm", 1.0), _g.get("dense", 1.0), not _g.get("fixed", False)))
        for _item in self.items:
            _v = along(_item.lead, 3) if _item.kind == "wind" else ()
            _axis = max(range(3), key=lambda _a: abs(_v[_a])) if len(_v) else 0
            if len(_v) and all(_o[0] != _axis for _o in _all):
                _all += [(_axis, _high, SIDE * _high, 0.0, SIDE, *_v, heat, 1.0, True) for _high in (False, True)]
        return _all

    def goes(self, item):
        """Whether it, or its surface, has a velocity of its own."""
        return any(_k in item.given for _k in ("moving", "turning", "sliding"))

    def placed(self, item, point, time):
        """Where a point of what stands there, that is at (x, y) as the text has it, is at a time."""
        _middle = np.array(self.middle(item))
        _a, _way = item.given.get("turning", 0) * time, np.asarray(point, float) - _middle
        _c, _s = math.cos(_a), math.sin(_a)
        return _middle + np.array(along(item.given.get("moving", ()), 2)) * time + [_c * _way[0] - _s * _way[1], _s * _way[0] + _c * _way[1]]

    def _moved(self, item, places, time):
        """The velocity its surface has at each place."""
        _d = len(places)
        _v = np.zeros((_d, *places[0].shape)) + np.array(along(item.lead if item.kind == "flow" else (), _d))[(...,) + (None,) * _d]
        for _name in ("moving", "sliding"):
            if _name in item.given:
                _v += np.array(along(item.given[_name], _d))[(...,) + (None,) * _d]
        if "turning" in item.given:
            _p = self._from_centre(item, places, time)
            _v[0] -= item.given["turning"] * _p[1]
            _v[1] += item.given["turning"] * _p[0]
        return _v
