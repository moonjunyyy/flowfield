"""What the program shows of a fluid: a plane of it, and its story in time."""
import dataclasses
import os

import numpy as np
from m00nny_utils.util.params import describe, param

from . import glyphs
from .fluid import Fluid, Settings
from .scene import Scene
from .words import say

SHOWN = {                                       # name; what the colours mean: a title, words for low, middle, high; is it a size
    "spin": (say("spin", "회전"), say("Which way it turns", "도는 방향"), say("clockwise", "시계 방향"), say("none", "안 돎"), say("the other way", "반시계 방향"), False),
    "speed": (say("speed", "빠르기"), say("How fast it goes", "빠르기"), say("still", "멈춤"), "", say("fast", "빠름"), True),
    "warmth": (say("heat", "열"), say("Heat, against the beginning", "처음보다 뜨거운가"), say("colder", "식음"), say("the same", "그대로"), say("hotter", "데워짐"), False),
    "pressure": (say("pressure", "압력"), say("Pressure, against its mean", "평균보다 센 압력인가"), say("low", "낮음"), say("mean", "평균"), say("high", "높음"), False),
    "density": (say("density", "밀도"), say("Density, against the beginning", "처음보다 빽빽한가"), say("thin", "옅음"), say("the same", "그대로"), say("dense", "짙음"), False),
    "lopsided": (say("shape", "찌그러짐"), say("How far the heat is from round", "열이 찌그러진 정도"), say("round", "둥긂"), "", say("stretched", "길쭉함"), True),
    "trade": (say("trade", "주고받기"), say("Motion and heat trade", "운동과 열의 주고받기"), say("heat to motion", "열 → 운동"), say("none", "없음"), say("motion to heat", "운동 → 열"), False)}
EXAMPLES = {
    "ball": (say("ball", "공"), "wind 1 0\nwall circle at 25% 51% size 0.8\nheat 2\ntau 0.004\n"),
    "pipe": (say("neck", "좁은 목"), "wind 0.5 0\nwall where abs(y - pi) > 1.7 - 1.0 * exp(-(x - 2.5)^2 / 0.3)\nheat 2\ntau 0.004\n"),
    "paddle": (say("paddle", "날개"), "start still\nwall box at 50% 50% size 3 0.35 turning 1\nheat 2\ntau 0.004\n"),
    "heater": (say("heater", "데우기"), "wind 0.6 0\nheat 6 circle at 25% 50% size 0.7\nheat 2\ntau 0.004\n"),
    "layers": (say("layers", "스치기"), "start layers\nheat 2\ntau 0.004\n"),
    "random": (say("random", "마구"), "start random\nheat 2\ntau 0.004\n"),
    "vortices": (say("swirls", "소용돌이"), "u = sin(x) * cos(y) + 0.1 * sin(2*y)\nv = -cos(x) * sin(y)\nheat 2\ntau 0.004\n"),
    "own": (say("mine", "내 것"), "")}
TOOLS = {"line": say("line", "선"), "circle": say("ball", "공"), "box": say("box", "상자"), "flow": say("push", "밀기"), "heat": say("heat", "데우기"), "erase": say("erase", "지우기")}
SCENE_HELP = "What stands in the box and how it begins: a file, or the text itself (see the readme)"
_OF = {_p.name: _p for _p in describe(Settings)}


def _again(name, **more):
    """A setting of the fluid, as the panel has it."""
    _p = _OF[name]
    return param(_p.default, **{_k: getattr(_p, _k) for _k in ("low", "high", "choices", "help", "label")} | more)


@dataclasses.dataclass
class ProgramSettings:
    example: str = param("own", choices=tuple(EXAMPLES), names=[_e[0] for _e in EXAMPLES.values()], tiles=True, glyph=glyphs.example, label=say("Begin with", "시작"),
                         help="A scene to begin with")
    show: str = param("spin", choices=tuple(SHOWN), names=[_s[0] for _s in SHOWN.values()], tiles=True, glyph=glyphs.show, label=say("Look at", "보기"),
                      help="spin: vorticity; speed; warmth: heat; pressure; density; lopsided: Theta out of round; trade: motion to heat")
    tau: float = _again("tau", log=True, glyph=glyphs.tau, label=say("Memory  τ", "기억  τ"))
    heat: float = _again("heat", log=True, glyph=glyphs.heat, label=say("Heat", "열"))
    pause: bool = param(False, button=True, label=say("Pause", "멈춤 / 계속"))
    again: bool = param(False, button=True, label=say("Again", "처음부터"))
    file: bool = param(False, button=True, label=say("File ..", "파일 .."), help="A scene, a picture, an SVG, an STL or an OBJ; or drop it on the window")
    tool: str = param("line", choices=tuple(TOOLS), names=list(TOOLS.values()), tiles=True, glyph=glyphs.tool, label=say("Draw on the picture", "그림 위에 그리기"),
                      help="What a drag on the picture puts there")
    scene: str = param("", lines=True, names=[say("Apply  (Ctrl+Enter)", "적용  (Ctrl+Enter)")], label=say("Scene", "장면"), help=SCENE_HELP)
    dimensions: int = _again("dimensions", more=True, label=say("Dimensions", "차원"))
    grid: int = _again("grid", more=True, label=say("Grid", "격자"))
    equation: str = _again("equation", more=True, names=[say("field: velocity and heat tensor", "장: 유속과 열텐서"), "Navier–Stokes"], label=say("Equation", "방정식"))
    gas: bool = _again("gas", more=True, label=say("Compressible", "압축성"))
    inner: int = _again("inner", more=True, label=say("Heat within a molecule", "분자 안의 열 방향"))
    order: int = _again("order", more=True, label=say("Cut after order", "절단 차수"))
    bath: bool = _again("bath", more=True, label=say("Heat held from outside", "열을 밖에서 붙들기"))
    cut: bool = _again("cut", more=True, label="D")
    power: float = _again("power", more=True, label=say("Power", "구동"))
    graph: str = param("energy", choices=("energy", "information"), names=[say("energy", "에너지"), say("information", "정보량")], more=True, label=say("Graph", "그래프"), help="What is drawn against time")
    start: str = _again("start", more=True, label=say("Start", "처음 속도"))
    seed: int = _again("seed", more=True, label=say("Seed", "난수"))
    close: float = _again("close", more=True, log=True, label=say("Closeness of D", "D 의 정밀도"))
    until: float = param(10.0, low=0.1, high=1000.0, more=True, label=say("Until", "끝 시간"), help="The time at which it stops")


def scene_of(settings, folder=None):
    """The settings with what the scene says of them, and the scene: its text, the file it is in, or the example's.
    folder: where the files it names are, when the setting is the text itself."""
    _text, _folder = settings.scene or EXAMPLES[settings.example][1], folder or "."
    if folder is None and "\n" not in _text and os.path.isfile(_text):
        _folder = os.path.dirname(os.path.abspath(_text))
        with open(_text, encoding="utf-8") as f:
            _text = f.read()
    _infos = {_p.name: _p for _p in describe(settings) if _p.name in _OF or _p.name == "until"}
    _scene = Scene(_text, _folder, {_n: _p.type for _n, _p in _infos.items()})
    return dataclasses.replace(settings, **{_n: _infos[_n].check(_v) for _n, _v in _scene.settings.items()}), _scene


def _cut(fluid):
    """What picks the plane that is shown out of a field."""
    return (Ellipsis, fluid.settings.grid // 2) if fluid.settings.dimensions == 3 else (Ellipsis,)


def plane(fluid, show, fields=None, finer=1):
    """A picture (rows upward along the second axis, columns along the first; not a number where it is solid); in three
    dimensions of the middle of the third. finer: with so many points between two places, for a smoother edge of what is solid."""
    _d, _at = fluid.settings.dimensions, _cut(fluid)
    _u, _L, _t = fields or fluid.fields()
    _u, _L, _t = _u[_at], _L[_at], None if _t is None else _t[_at]
    if show == "speed":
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
        _p = np.where(_between(fluid.solid[_at], finer) > 0.5, np.nan, _between(_p, finer))
    return _p.T


def _between(a, finer):
    """Straight lines between the places, round the box."""
    for _axis in (0, 1) if finer > 1 else ():
        _next = np.roll(a, -1, _axis)
        a = np.stack([a + _i / finer * (_next - a) for _i in range(finer)], _axis + 1).reshape(*(_n * (finer if _k == _axis else 1) for _k, _n in enumerate(a.shape)))
    return a


def story(settings, seen=lambda fluid, rows: None, cancelled=lambda: False, times=200):
    """Runs the fluid to its end; seen(fluid, what was measured so far) after each part."""
    settings, _scene = scene_of(settings)
    _fluid = Fluid(settings, scene=_scene)
    _rows = [_fluid.measure()]
    seen(_fluid, _rows)
    for _i in range(1, times + 1):
        if cancelled():
            break
        _fluid.advance(settings.until * _i / times)
        _rows.append(_fluid.measure())
        seen(_fluid, _rows)
    return _fluid, _rows


def curves(rows, graph="energy"):
    _t = np.array([_r["time"] for _r in rows])
    _of = {_k: np.array([_r[_k] for _r in rows]) for _k in ("motion", "warmth", "information")}
    if graph == "information":
        return [(_t, _of["information"] - _of["information"][0], say("Information made", "늘어난 정보량"))]
    _gained = _of["warmth"] - _of["warmth"][0]
    return [(_t, _of["motion"], say("Motion", "운동")), (_t, _gained, say("Heat gained", "늘어난 열")), (_t, _of["motion"] + _gained, say("Both", "둘의 합"))]


def report(rows):
    _a, _b = rows[0], rows[-1]
    _gained = _b["warmth"] - _a["warmth"]
    _line = say(f"t = {_b['time']:.3g}   motion {_b['motion']:.4g}   heat {_gained:+.4g}   from outside {_b['motion'] + _gained - _a['motion']:+.2g}",
                f"t = {_b['time']:.3g}   운동 {_b['motion']:.4g}   열 {_gained:+.4g}   밖에서 온 것 {_b['motion'] + _gained - _a['motion']:+.2g}")
    return _line + (say("   Theta is no variance at", "   Θ 가 분산이 아닌 자리") + f" {100 * _b['broken']:.2g} %" if _b["broken"] else "")
