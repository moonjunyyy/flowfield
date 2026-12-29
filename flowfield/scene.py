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

SIDE = 2 * math.pi                              # of the box
STIFF = 100.0                                   # the rate at which a wall holds the fluid
BLOWN = 40.0                                    # and a wind, over the band it is blown in
BAND = 0.1                                      # of the box
STARTS = ("still", "layers", "random", "taylor-green")


class Scene(Shapes):
    """items: wall, flow (held at a velocity), heat (held at a heat), wind."""
    LOW, SIDE, PERIODIC = 0.0, SIDE, True
    SHAPED, FORMULAS, LINES = ("wall", "flow", "heat"), ("u", "v", "w", "heat"), "wind, start"
    WORDS = {"moving": 3, "sliding": 3, "turning": 1, "heat": 1}
    start = None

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
        return head in ("wind", "start")

    # ── what it makes ──

    def begin(self, places, usual):
        """The velocity at the beginning; places: x, y(, z); usual(start): one of STARTS."""
        _d = len(places)
        _u = np.zeros((_d, *places[0].shape))
        if any(_n in self.formulas for _n in "uvw"):
            for _i, _n in enumerate("uvw"[:_d]):
                if _n in self.formulas:
                    _u[_i] = self.formulas[_n](places)
        elif self.start != "still" and (self.start or not self.items):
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

    def holds(self, places, heat, time=0.0):
        """rate, velocity, heat (not a number where it is kept) what is solid (0 .. 1) and where a wind comes in, of the lines at this time; None: nothing."""
        if not self.items:
            return None
        _d, _shape = len(places), places[0].shape
        _rate, _velocity, _heat, _solid, _blown = np.zeros(_shape), np.zeros((_d, *_shape)), np.full(_shape, np.nan), np.zeros(_shape), np.zeros(_shape, bool)
        for _item in self.items:
            if _item.kind == "wind":
                _v = along(_item.lead, _d)
                _axis = int(np.argmax(np.abs(_v)))
                _x = places[_axis] / SIDE
                _x = (_x if _v[_axis] > 0 else (1 - _x) % 1) / BAND
                _part, _pull, _moved, _held = np.where(_x < 1, np.sin(np.pi * np.clip(_x, 0, 1)) ** 2, 0), BLOWN, np.array(_v)[(...,) + (None,) * _d], heat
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
            _blown = np.where(_over, _item.kind == "wind", _blown)
        return _rate, _velocity, _heat, _solid, _blown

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
