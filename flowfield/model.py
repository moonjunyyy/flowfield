"""The program: the fluid as a simulator (m00nny_utils.simulator): its scenes, what is shown of it, its story in time."""
import dataclasses
import re
import sys

import numpy as np
from m00nny_utils.simulator import program
from m00nny_utils.simulator.program import Example, Simulator, Tool, View, of
from m00nny_utils.util.params import param
from m00nny_utils.util.units import prefixed, said
from m00nny_utils.util.words import say

from . import glyphs
from .fluid import Fluid, Settings
from .scene import SIDE, Scene
from .units import GASES, Units

VIEWS = {
    "spin": View(say("spin", "회전"), say("Which way it turns", "도는 방향"), say("clockwise", "시계 방향"), say("none", "안 돎"), say("the other way", "반시계 방향"), False, glyphs.show("spin")),
    "speed": View(say("speed", "빠르기"), say("How fast it goes", "빠르기"), say("still", "멈춤"), "", say("fast", "빠름"), True, glyphs.show("speed")),
    "warmth": View(say("warmth", "온도"), say("Temperature, against the beginning", "처음과의 온도 차"), say("colder", "식음"), "", say("hotter", "데워짐"), False, glyphs.show("warmth")),
    "pressure": View(say("pressure", "압력"), say("Pressure, against its mean", "평균보다 센 압력인가"), say("low", "낮음"), say("mean", "평균"), say("high", "높음"), False, glyphs.show("pressure")),
    "density": View(say("density", "밀도"), say("Density, against the beginning", "처음보다 빽빽한가"), say("thin", "옅음"), say("the same", "그대로"), say("dense", "짙음"), False, glyphs.show("density")),
    "lopsided": View(say("shape", "찌그러짐"), say("How far the velocity variance is from round", "속도 분산이 찌그러진 정도"), say("round", "둥긂"), "", say("stretched", "길쭉함"), True, glyphs.show("lopsided")),
    "grains": View(say("grains", "입자"), say("How much of a place is grains", "입자가 차지한 정도"), say("none", "없음"), "", say("crowded", "빽빽함"), True, glyphs.show("grains")),
    "trade": View(say("trade", "주고받기"), say("Motion and heat trade", "운동과 열의 주고받기"), say("heat to motion", "열 → 운동"), say("none", "없음"), say("motion to heat", "운동 → 열"), False, glyphs.show("trade"))}
EXAMPLES = {
    "ball": Example(say("ball", "공"), "wind 1 0\nwall circle at 25% 51% size 0.8\ndamping 250\ndiffusion 0.008\n", glyphs.example("ball")),
    "pipe": Example(say("neck", "좁은 목"), "wind 0.5 0\nwall where abs(y - pi) > 1.7 - 1.0 * exp(-(x - 2.5)^2 / 0.3)\ndamping 250\ndiffusion 0.008\n", glyphs.example("pipe")),
    "paddle": Example(say("paddle", "날개"), "start still\nwall box at 50% 50% size 3 0.35 turning 1\ndamping 250\ndiffusion 0.008\n", glyphs.example("paddle")),
    "heater": Example(say("heater", "데우기"), "wind 0.6 0\nheat 6 circle at 25% 50% size 0.7\ndamping 250\ndiffusion 0.008\n", glyphs.example("heater")),
    "layers": Example(say("layers", "스치기"), "start layers\ndamping 250\ndiffusion 0.008\n", glyphs.example("layers")),
    "random": Example(say("random", "마구"), "start random\ndamping 250\ndiffusion 0.008\n", glyphs.example("random")),
    "vortices": Example(say("swirls", "소용돌이"), "u = sin(x) * cos(y) + 0.1 * sin(2*y)\nv = -cos(x) * sin(y)\ndamping 250\ndiffusion 0.008\n", glyphs.example("vortices")),
    "ink": Example(say("ink", "잉크"), "wind 0.5 0\nwall where abs(y - pi) > 1.7 - 1.0 * exp(-(x - 2.5)^2 / 0.3)\ngrains 110 rod size 0.5 0.04 density 1.4\ngrains 2% ball size 0.12 density 2.2\ndamping 50\ndiffusion 0.04\n", glyphs.example("ink")),
    "own": Example(say("mine", "내 것"), "", glyphs.example("own"))}
GROUPS = {
    "begin": (say("Begin", "시작"), say("Take an example, then change it below.", "예를 하나 고른 뒤 아래 단계에서 바꿉니다.")),
    "scene": (say("1  Shape", "1  형상"), say("A drag on the picture puts a body, a push or a heater there; the text has every line of it.", "그림 위를 끌면 물체, 미는 곳, 데우는 곳이 놓입니다. 글에는 모든 설정이 한 줄씩 있습니다.")),
    "medium": (say("2  Fluid", "2  유체"), say("Which gas the box is read as: it settles how long the box is and how fast 1 is.", "상자를 어떤 기체로 읽을지. 이것이 상자의 길이와 속도 1 의 크기를 정합니다.")),
    "applied": (say("3  What is put on", "3  거는 것"), say("How it begins, and what is given to it from outside. Wind, heaters and moving bodies are lines of the shape.", "어떻게 시작하고 밖에서 무엇을 주는지. 바람, 데우기, 움직이는 물체는 형상의 줄입니다.")),
    "solve": (say("4  Solution", "4  풀이"), say("The equation and how finely it is solved.", "어느 방정식을 얼마나 잘게 푸는지.")),
    "result": (say("5  Result", "5  결과"), say("What the curve under the picture is.", "그림 아래 곡선으로 무엇을 볼지."))}
_UNIT = {"spin": ("1/s", lambda _u: 1 / _u.time), "speed": ("m/s", lambda _u: _u.velocity), "warmth": ("K", lambda _u: _u.warmth), "pressure": ("Pa", lambda _u: _u.pressure),
         "density": ("kg/m³", lambda _u: _u.density), "trade": ("W/m³", lambda _u: _u.power)}
TOOLS = {**Simulator.TOOLS, "flow": Tool(say("push", "밀기")), "heat": Tool(say("heat", "데우기"))}
TOOLS["erase"] = TOOLS.pop("erase")             # the last
PART = 0.05                                     # of time, between two pictures


@dataclasses.dataclass
class ProgramSettings:
    example: str = program.begin_with(EXAMPLES)
    show: str = program.look_at(VIEWS)
    medium: str = param("air", choices=(*GASES, "none"), names=[*(_g.name for _g in GASES.values()), say("none: numbers of the equation", "없음: 식의 수 그대로")], group="medium", label=say("Read as", "읽을 기체"), help="The equation has no size of its own; the gas gives it one")
    temperature: float = param(300.0, low=100.0, high=3000.0, group="medium", more=True, unit="K", label=say("Its temperature", "기체의 온도"), help="Of the gas that it is read as: its viscosity and density follow")
    pressure: float = param(1.0, low=1e-4, high=100.0, log=True, group="medium", more=True, unit="atm", label=say("Its pressure", "기체의 압력"), help="Of the gas that it is read as")
    damping: float = param(20.0, low=0.1, high=1000.0, log=True, group="medium", glyph=lambda _v: glyphs.tau(1 / _v), label=say("Damping coefficient  γ", "감쇠계수  γ"),
                          help="How fast a lopsided heat becomes round again: 1 over the time that takes")
    diffusion: float = param(0.05, low=1e-5, high=100.0, log=True, group="medium", glyph=lambda _v: glyphs.heat(min(250 * _v, 100)), label=say("Diffusion coefficient of momentum  ν", "운동량 확산계수  ν"),
                            help="The kinematic viscosity, which is the heat over the damping")
    pause: bool = program.pause()
    again: bool = program.again()
    file: bool = program.file()
    tool: str = program.draw_with(TOOLS)
    scene: str = program.scene()
    dimensions: int = of(Settings, "dimensions", group="solve", label=say("Dimensions", "차원"))
    grid: int = of(Settings, "grid", group="solve", label=say("Cells along a side", "한 변의 셀 수"))
    equation: str = of(Settings, "equation", group="solve", names=[say("field: velocity and heat tensor", "장: 유속과 열텐서"), "Navier–Stokes"], label=say("Equation", "방정식"))
    gas: bool = of(Settings, "gas", group="medium", label=say("Compressible", "압축성"))
    by: str = of(Settings, "by", group="solve", names=[say("Gaussian cells", "가우시안 셀"), say("cells dealt out anew", "스텝마다 다시 나누는 셀"), say("a grid", "격자")], label=say("Solved by", "푸는 방식"))
    lean: bool = of(Settings, "lean", group="solve", more=True, label=say("Cells by the velocity too", "셀을 속도로도 나눔"))
    inner: int = of(Settings, "inner", group="medium", more=True, label=say("Heat within a molecule", "분자 안의 열 방향"))
    order: int = of(Settings, "order", group="solve", label=say("Cut after order", "절단 차수"))
    bath: bool = of(Settings, "bath", group="applied", label=say("Heat held from outside", "열을 밖에서 붙들기"))
    cut: bool = of(Settings, "cut", group="solve", more=True, label="D")
    power: float = of(Settings, "power", group="applied", label=say("Power", "구동"))
    graph: str = param("energy", choices=("energy", "information", "grains"), names=[say("energy", "에너지"), say("information", "정보량"), say("rods in line", "막대의 정렬")], group="result", label=say("Graph", "그래프"), help="What is drawn against time")
    start: str = of(Settings, "start", group="applied", label=say("Start", "처음 속도"))
    seed: int = of(Settings, "seed", group="applied", more=True, label=say("Seed", "난수"))
    close: float = of(Settings, "close", group="solve", more=True, log=True, label=say("Closeness of D", "D 의 정밀도"))
    until: float = param(10.0, low=0.1, high=1000.0, group="solve", label=say("Until", "끝 시간"), help="The time at which it stops")

    @property
    def tau(self):
        return 1 / self.damping

    @property
    def heat(self):
        """The variance of the velocities along a line."""
        return self.diffusion * self.damping


@dataclasses.dataclass
class Story:
    """A fluid and what was measured of it so far."""
    fluid: Fluid
    rows: list

    @property
    def time(self):
        return self.fluid.time


class Flowfield(Simulator):
    NAME, TITLE = "flowfield", say("A fluid of motion and heat", "운동과 열의 유체")
    DESCRIPTION = "A fluid as its mean velocity and its heat tensor, which trade with each other."
    X_LABEL, Y_LABEL = say("Time", "시간"), say("Energy", "에너지")
    EXAMPLES, VIEWS, TOOLS, GROUPS, FIRST = EXAMPLES, VIEWS, TOOLS, GROUPS, "ball"
    Settings, Scene = ProgramSettings, Scene
    LOOKS = Simulator.LOOKS | {"graph", "medium", "temperature", "pressure"}
    FRESH = frozenset({"dimensions", "grid", "start", "seed"})

    def main(self, argv=None):
        """--tau and --heat of earlier versions are still understood."""
        _words = [_p for _w in (sys.argv[1:] if argv is None else argv) for _p in (_w.split("=", 1) if _w.startswith(("--tau=", "--heat=")) else (_w,))]
        _old = {}
        for _name in ("tau", "heat"):
            while f"--{_name}" in _words[:-1]:
                _i = _words.index(f"--{_name}")
                _old[_name] = _words[_i + 1]
                del _words[_i:_i + 2]
        return super().main(_words + [_w for _l in _coefficients(_old.get("tau"), _old.get("heat")) for _w in (f"--{_l.split()[0]}", _l.split()[1])])

    def read(self, text):
        """The lines `tau 0.02` and `heat 2` of earlier versions, as the coefficients they are; `heat 6 circle ..` is a place that is warmed."""
        _old = {_n: re.findall(rf"(?m)^\s*{_n}\s+([\d.eE+-]+)\s*(?:#.*)?$", text) for _n in ("tau", "heat")}
        if not any(_old.values()):
            return text
        _lines = [_l for _l in text.splitlines() if not re.match(r"\s*(tau|heat)\s+[\d.eE+-]+\s*(#.*)?$", _l)]
        return "\n".join(_lines + _coefficients(*(_old[_n][-1] if _old[_n] else None for _n in ("tau", "heat")))) + "\n"

    def window(self, settings):
        if settings.until == ProgramSettings.until:
            settings = dataclasses.replace(settings, until=200.0)       # someone looks on
        return super().window(settings)

    def play(self, settings, scene, before):
        if before is None:
            _fluid = Fluid(settings, scene=scene)
            before = Story(_fluid, [_fluid.measure()])
        else:
            before.fluid.follow(settings, scene)
        yield before, 0.0
        _fluid = before.fluid
        while _fluid.time < settings.until - 1e-9:
            _next = min(settings.until, _fluid.time + PART)
            _passed = _next - _fluid.time
            _fluid.advance(_next)
            before.rows.append(_fluid.measure())
            yield before, _passed

    def fineness(self, settings):
        return (3,)

    @staticmethod
    def units(settings):
        return None if settings.medium == "none" else Units(settings.medium, settings.damping, settings.diffusion, settings.temperature, settings.pressure)

    def _of_one(self, settings):
        """(how much a 1 of what is shown is, its unit)."""
        if settings.show == "grains":
            return 100.0, "%"
        _units = self.units(settings)
        if _units is None or settings.show not in _UNIT:
            return 1.0, ""
        _unit, _one = _UNIT[settings.show]
        return (_one(_units), _unit) if _unit in ("m/s", "K") else prefixed(_one(_units), _unit)

    def unit(self, state, settings):
        _units = self.units(settings)
        if _units is None:
            return "", 1.0
        _one, _unit = prefixed(_units.length * SIDE, "m")
        return _unit, _one / SIDE

    def axes(self, settings):
        _units = self.units(settings)
        if _units is None:
            return self.X_LABEL, self.Y_LABEL
        _y = {"energy": say("Energy (kJ/m³)", "에너지 (kJ/m³)"), "information": say("Information", "정보량"), "grains": say("In line", "정렬")}[settings.graph]
        return f"{self.X_LABEL} ({prefixed(_units.time, 's')[1]})", _y

    def picture(self, state, settings, fine):
        return plane(state.fluid, settings.show, finer=fine) * self._of_one(settings)[0]

    def view(self, state, settings):
        if settings.show == "density" and not state.fluid.settings.gas:
            return View("", say("The density is kept at 1 (not compressible)", "밀도를 1로 고정해 두었습니다 (압축성 꺼짐)")), 1.0
        _view, _scale = super().view(state, settings)
        return _view._replace(unit=self._of_one(settings)[1]), _scale

    def curves(self, state, settings):
        _all, _units = curves(state.rows, settings.graph), self.units(settings)
        if _units is None:
            return _all
        _high = _units.pressure / 1000 if settings.graph == "energy" else 1.0
        return [(_t * prefixed(_units.time, "s")[0], _y * _high, _n) for _t, _y, _n in _all]

    def report(self, state, settings):
        _units, _line = self.units(settings), report(state.rows)
        if _units is None:
            return _line
        return say(f"As {_units.gas.name}: the box is {said(_units.length * SIDE, 'm')} wide, a speed of 1 is {_units.velocity:.3g} m/s, {said(state.time * _units.time, 's')} have passed.   ",
                   f"{_units.gas.name} {settings.temperature:g} K 기준: 상자 폭 {said(_units.length * SIDE, 'm')}, 속도 1 은 {_units.velocity:.3g} m/s, {said(state.time * _units.time, 's')} 지남.   ") + _line

    def flow(self, state, settings):
        _fluid, _at = state.fluid, _cut(state.fluid)
        return _fluid.fields()[0][:2][_at], None if _fluid.solid is None else _fluid.solid[_at]

    def outlines(self, state, settings):
        _g = state.fluid.grains
        return None if _g is None else _g.lines(SIDE / 2)

    def drawn(self, tool, a, b, settings):
        _n = lambda *_v: " ".join(f"{_x:.2f}" for _x in _v)     # noqa: E731
        _far = float(np.hypot(*(b - a)))
        if tool in ("flow", "heat") and _far > 0.015 * SIDE:
            return {"flow": f"flow {_n(*(b - a))} circle at {_n(*a)} size 0.6",
                    "heat": f"heat {_n(4 * settings.heat)} circle at {_n(*a)} size {_n(2 * _far)}"}[tool]
        return super().drawn(tool, a, b, settings)

    def table(self, state, settings, scene):
        return list(state.rows[0]), [list(_r.values()) for _r in state.rows]


def _coefficients(tau, heat):
    """The lines that say the same in coefficients; None: not said."""
    if tau is None and heat is None:
        return []
    _p = ProgramSettings()
    _tau, _heat = float(tau) if tau is not None else _p.tau, float(heat) if heat is not None else _p.heat
    return [f"damping {1 / _tau:.12g}", f"diffusion {_heat * _tau:.12g}"]


def scene_of(settings, folder=None):
    return Flowfield().scene_of(settings, folder)


def _cut(fluid):
    """What picks the plane that is shown out of a field."""
    return (Ellipsis, fluid.settings.grid // 2) if fluid.settings.dimensions == 3 else (Ellipsis,)


def plane(fluid, show, fields=None, finer=1):
    """A picture (rows upward along the second axis, columns along the first; not a number where it is solid); in three
    dimensions of the middle of the third. finer: with so many points between two places, for a smoother edge of what is solid."""
    _d, _at = fluid.settings.dimensions, _cut(fluid)
    _u, _L, _t = fields or fluid.fields()
    _u, _L, _t = _u[_at], _L[_at], None if _t is None else _t[_at]
    if show == "grains":
        _p = np.zeros(_u[0].shape) if fluid.grains is None else fluid.grains.share(fluid.settings.grid)[_at]
    elif show == "speed":
        _p = np.sqrt((_u**2).sum(0))
    elif show == "pressure":
        _p = fluid.pressure()
        _p = (_p - (_p.mean() if fluid.solid is None else _p[fluid.solid < 0.5].mean()))[_at]
    elif show == "density":
        _p = fluid.density()[_at] - 1
    elif show == "spin":
        _p = _L[1, 0] - _L[0, 1]
    else:
        _S = 0.5 * (_L + _L.swapaxes(0, 1))
        if _t is None:                          # what Theta would be for a viscosity
            _t = fluid.settings.heat * (np.eye(_d)[..., None, None] - 2 * fluid.settings.tau * _S)
        _round = np.einsum("ii...->...", _t) / _d
        _out = _t - np.eye(_d)[..., None, None] * _round
        _p = (_round - fluid.settings.heat if show == "warmth" else np.sqrt((_out**2).sum((0, 1))) / _round if show == "lopsided"
              else -(_out * _S).sum((0, 1)))
    if fluid.solid is not None:
        _p = np.where(_solid(fluid, finer) if finer > 1 and fluid.cells and _d == 3 else _between(fluid.solid[_at], finer) > 0.5, np.nan, _between(_p, finer))
    return _p.T


def _solid(fluid, finer):
    """Where it is solid on the plane that is shown, of the shapes themselves: in space the places lie too far apart to tell."""
    _many = fluid.settings.grid * finer
    _p = np.meshgrid(*(np.arange(_many) * SIDE / _many,) * 2, [fluid.settings.grid // 2 * SIDE / fluid.settings.grid], indexing="ij")
    return np.any([fluid.scene._inside(_i, list(_p), fluid.time)[..., 0] for _i in fluid.scene.items if _i.kind == "wall"], axis=0)


def _between(a, finer):
    """Straight lines between the places, round the box."""
    for _axis in (0, 1) if finer > 1 else ():
        _next = np.roll(a, -1, _axis)
        a = np.stack([a + _i / finer * (_next - a) for _i in range(finer)], _axis + 1).reshape(*(_n * (finer if _k == _axis else 1) for _k, _n in enumerate(a.shape)))
    return a


def curves(rows, graph="energy"):
    _t = np.array([_r["time"] for _r in rows])
    _of = {_k: np.array([_r[_k] for _r in rows]) for _k in ("motion", "warmth", "information")}
    if graph == "information":
        return [(_t, _of["information"] - _of["information"][0], say("Information made", "늘어난 정보량"))]
    if graph == "grains":
        return [(_t, np.array([_r.get("aligned", 0.0) for _r in rows]), say("Rods in line (1: all one way)", "막대의 정렬 (1: 모두 한쪽)"))]
    _gained = _of["warmth"] - _of["warmth"][0]
    return [(_t, _of["motion"], say("Motion", "운동")), (_t, _gained, say("Heat gained", "늘어난 열")), (_t, _of["motion"] + _gained, say("Both", "둘의 합"))]


def report(rows):
    _a, _b = rows[0], rows[-1]
    _gained = _b["warmth"] - _a["warmth"]
    _line = say(f"t = {_b['time']:.3g}   motion {_b['motion']:.4g}   heat {_gained:+.4g}   from outside {_b['motion'] + _gained - _a['motion']:+.2g}",
                f"t = {_b['time']:.3g}   운동 {_b['motion']:.4g}   열 {_gained:+.4g}   밖에서 온 것 {_b['motion'] + _gained - _a['motion']:+.2g}")
    if "carried" in _b:
        _line += say(f"   grains carry {_b['carried']:.3g}", f"   입자의 운동 {_b['carried']:.3g}") + (say(f", rods in line {_b['aligned']:.2f}", f", 막대의 정렬 {_b['aligned']:.2f}") if _b["aligned"] else "")
    return _line + (say("   Theta is no variance at", "   Θ 가 분산이 아닌 자리") + f" {100 * _b['broken']:.2g} %" if _b["broken"] else "")
