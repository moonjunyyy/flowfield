"""The window: the fluid as it moves, its story under it, and beside it the settings and the scene.

The scene is one text. What is drawn on the picture, a file dropped on the window and an example are lines of it, and a slider
whose setting a line names changes that line: so the text always says what is there."""
import dataclasses
import math
import os
import re
import time

import numpy as np
from m00nny_utils.gui.window import Window

from . import model
from .fluid import Fluid
from .scene import SIDE, line_for
from .tracers import Tracers
from .words import say

FINER = 3                                       # points of the picture for a place
PART = 0.05                                     # of time, between two pictures
LOOKS = {"show", "graph", "tool"}               # change what is seen, not the fluid
FRESH = {"dimensions", "grid", "start", "seed"}     # ask for another beginning; the rest goes on from here


class Program(Window):
    def __init__(self, settings):
        if settings.example == "own" and not settings.scene:
            settings.example = "ball"
        super().__init__(settings, say("A fluid of motion and heat", "운동과 열의 유체"), x_label=say("Time", "시간"), y_label=say("Energy", "에너지"), width=1260, height=960)
        self._fluid, self._rows, self._tracers, self._paused = None, [], Tracers(), False
        self._scale, self._from, self._folder, self._wrong, self._scene, self._sketch = {}, None, ".", "", None, None
        self.span(0, SIDE, 0, SIDE, True)
        if settings.scene and "\n" not in settings.scene and os.path.isfile(settings.scene):
            self.filed(settings.scene)
        else:
            self.changed(["scene" if settings.scene else "example"])

    # ── what the user does ──

    def changed(self, names):
        _names, _s = set(names), self.settings
        if "show" in _names:
            self._explain()
        if "example" in _names and _s.example != "own":
            self._folder = "."
            return self.write(model.EXAMPLES[_s.example][1], fresh=True, own=False)
        if "scene" in _names:
            return self.write(_s.scene)
        if _names <= LOOKS:
            return self.submit("look", self.look)
        _text = _s.scene
        for _name in _names - LOOKS:            # the line that names a setting says what the slider says
            _text = re.sub(rf"(?m)^(\s*{_name}\s+)(?!.*\b(?:at|where|outside|points|from)\b)\S+", lambda _m: _m[1] + str(getattr(_s, _name)), _text)     # noqa: B023
        if _text != _s.scene:
            self.set("scene", _text)
        self.go(bool(_names & FRESH))

    def write(self, text, fresh=False, own=True):
        """The scene is this text now."""
        _before = self._scene
        self.set("scene", text)
        try:
            _settings, _scene = model.scene_of(dataclasses.replace(self.settings, scene=text or "\n"), self._folder)
        except (ValueError, OSError) as _error:
            self._wrong = str(_error)           # the fluid goes on as it was, and this stays in sight
            return self.status(self._wrong)
        self._wrong = ""
        if own and self.settings.example != "own":
            self.set("example", "own")
        for _name in _scene.settings:
            if getattr(self.settings, _name) != getattr(_settings, _name):
                fresh |= _name in FRESH
                self.set(_name, getattr(_settings, _name))
        _begins = lambda _s: (_s.start, {_k: _v.text for _k, _v in _s.begins.items()})      # noqa: E731
        self._scene = _scene
        self.go(fresh or _before is None or _begins(_before) != _begins(_scene))

    def pressed(self, name):
        if name == "pause":
            self._paused = not self._paused
        elif name == "again":
            self._paused = False
            self.go(True)
        else:
            self.ask_file(say("A scene, a picture, an SVG, an STL or an OBJ", "장면, 그림, SVG, STL, OBJ"))

    def filed(self, path):
        _line = line_for(path)
        if _line is not None:
            return self._add(_line)
        with open(path, encoding="utf-8") as f:
            _text = f.read()
        self._folder = os.path.dirname(os.path.abspath(path))
        self.write(_text, fresh=True)

    def pointed(self, stage, x, y):
        if stage == "begin":
            self._from = x, y
        if self._from is None or self._scene is None:
            return
        _a, _b, _tool = np.array(self._from), np.array([x, y]), self.settings.tool
        _far = math.hypot(*(_b - _a))
        if stage != "end":
            self._sketch = self._outline(_tool, _a, _b, _far)
            return self.segments(np.concatenate([self._tracers.segments(), self._sketch]))
        self._from, self._sketch = None, None
        if _tool == "erase":
            _at = self._scene.at(x, y, self._fluid.time if self._fluid else 0)
            if _at is not None:
                _lines = self._scene.text.splitlines()
                del _lines[_at]
                self.write("\n".join(_lines) + "\n")
            return
        if _far < 0.1:
            return
        _n = lambda *_v: " ".join(f"{_x:.2f}" for _x in _v)     # noqa: E731
        self._add({"line": f"wall line from {_n(*_a)} to {_n(*_b)} width 0.2",
                   "circle": f"wall circle at {_n(*_a)} size {_n(2 * _far)}",
                   "box": f"wall box at {_n(*(_a + _b) / 2)} size {_n(*np.maximum(np.abs(_b - _a), 0.1))}",
                   "flow": f"flow {_n(*(_b - _a))} circle at {_n(*_a)} size 0.6",
                   "heat": f"heat {_n(4 * self.settings.heat)} circle at {_n(*_a)} size {_n(2 * _far)}"}[_tool])

    @staticmethod
    def _outline(tool, a, b, far):
        if tool in ("circle", "heat"):
            _t = np.linspace(0, 2 * np.pi, 41)
            _p = a + far * np.stack([np.cos(_t), np.sin(_t)], -1)
        elif tool == "box":
            _p = np.array([a, [b[0], a[1]], b, [a[0], b[1]], a])
        else:
            _p = np.array([a, b])
        return np.concatenate([_p[:-1], _p[1:], np.ones((len(_p) - 1, 1))], -1) if tool != "erase" else np.zeros((0, 5))

    def _add(self, line):
        _text = self.settings.scene
        self.write(_text + ("" if not _text or _text.endswith("\n") else "\n") + line + "\n")

    # ── beside the window ──

    def go(self, fresh):
        _settings, _scene = self.settings, self._scene
        self.submit("run", lambda: self.play(_settings, _scene, fresh))

    def play(self, settings, scene, fresh):
        try:
            if fresh or self._fluid is None:
                self._fluid, self._rows, self._scale = Fluid(settings, scene=scene), [], {}
                self._explain()
            else:
                self._fluid.follow(settings, scene)
            _fluid = self._fluid
            if not self._rows:
                self._rows.append(_fluid.measure())
            self.look()
            while not self.cancelled() and _fluid.time < settings.until - 1e-9:
                if self._paused:
                    time.sleep(0.05)
                    continue
                _next = min(settings.until, _fluid.time + PART)
                _passed = _next - _fluid.time
                _fluid.advance(_next)
                self._rows.append(_fluid.measure())
                self.look(_passed)
        except (FloatingPointError, ValueError, RuntimeError) as _error:
            self.status(str(_error))

    def look(self, passed=0.0):
        """Shows the fluid as it is now; the specks move on by the time that has passed."""
        _fluid = self._fluid
        if _fluid is None:
            return
        _show, _fields = self.settings.show, _fluid.fields()
        _p = model.plane(_fluid, _show, _fields, FINER)
        _most = np.quantile(np.abs(_p[np.isfinite(_p)]), 0.995) if np.isfinite(_p).any() else 0.0
        if _show == "density" and not _fluid.settings.gas:
            self.legend(say("The density is kept at 1 (not compressible)", "밀도를 1로 고정해 두었습니다 (압축성 꺼짐)"), "", "", "")
            self._scale[_show] = 1.0
        else:
            self._explain()
            self._scale[_show] = max(_most, 0.98 * self._scale.get(_show, 0.0), 1e-6)       # not another one at each picture
        self.magnitude(model.SHOWN[_show][5])
        self.scale(self._scale[_show])
        self.field(_p)
        if passed:
            _at = model._cut(_fluid)
            self._tracers.move(_fields[0][:2][_at], None if _fluid.solid is None else _fluid.solid[_at], passed)
        _sketch = self._sketch
        self.segments(self._tracers.segments() if _sketch is None else np.concatenate([self._tracers.segments(), _sketch]))
        self.curves(model.curves(self._rows, self.settings.graph))
        self.status(self._wrong or model.report(self._rows))

    def _explain(self):
        self.legend(*model.SHOWN[self.settings.show][1:5])


def run(settings):
    if settings.until == model.ProgramSettings.until:
        settings.until = 200.0                  # someone looks on
    Program(settings).run()
    return 0
