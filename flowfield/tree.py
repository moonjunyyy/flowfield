"""The fluid as a tree: the steps of setting it up, what each word of the script has for settings, and what follows from them (Reynolds, Mach, Knudsen)."""
import math
import re

from m00nny_utils.simulator.model import COMPUTE, FROM_TO, XY, Branch, Field, compute
from m00nny_utils.util.units import said
from m00nny_utils.util.words import say

from .units import GASES, ROOM, SCALES

NAME = Field("name", say("Name", "이름"), "text", quoted=True)
ROUND = Field("round", say("Round corners", "모서리 둥글기"), unit="length", usual=0)
DEPTH = Field("z", say("Along z", "z 범위"), "pair", "length", words=FROM_TO)
SIDES = (("left", say("Left", "왼쪽")), ("right", say("Right", "오른쪽")), ("bottom", say("Bottom", "아래")), ("top", say("Top", "위")), ("front", say("Front", "앞")), ("back", say("Back", "뒤")))
KINDS = {"around": say("goes on at the other side", "반대쪽으로 이어짐"), "wall": say("wall", "닫힘(벽)"), "open": say("open", "열림")}


class FlowTree:
    WORD_NAMES = {"units": say("Units", "단위"), "size": say("Box", "상자"), "fluid": say("Gas", "기체"), "region": say("Box", "사각형"), "circle": say("Circle", "원"), "polygon": say("Polygon", "다각형"), "cylinder": say("Post", "기둥"),
                  "drawing": say("From a file", "그림 파일에서"), "edge": say("Side", "변"), "wind": say("Wind", "바람"), "temperature": say("Solid held at a temperature", "물체 온도"), "heater": say("Heater", "데우는 자리"),
                  "action": say("Action at a key", "키로 움직임"), "move": say("Moves on", "계속 이동"), "turn": say("Turns on", "계속 회전"), "tilt": say("Tilt", "기울임"), "grains": say("Grains", "입자"), "begin": say("Beginning", "처음 상태"),
                  "mesh": say("Cells", "셀"), "model": say("Equation", "방정식"), "run": say("Run", "실행"), "compute": say("Computing", "계산"), "place": say("Another script", "다른 스크립트")}
    NAMED = frozenset({"region", "circle", "polygon", "cylinder", "drawing", "temperature", "heater", "action", "move", "turn", "tilt"})
    KEYED, NEEDED = frozenset({"units", "size", "run", "compute"}), frozenset({"size"})

    def tree(self, scene):
        _solid = "z" in scene.sizes
        return [
            Branch("units", self.WORD_NAMES["units"], ("units",), True, note=lambda _s: ", ".join(_s.called[_k] for _k in ("length", "time", "velocity", "temperature")),
                   text=say("What the numbers of the script are in. A change here does not convert the numbers that are written.", "스크립트에 적힌 숫자의 단위. 바꿔도 이미 적힌 숫자는 환산하지 않습니다.")),
            Branch("size", self.WORD_NAMES["size"], ("size",), True, note=lambda _s: " × ".join(f"{_b - _a:g}" for _a, _b in _s.sizes.values()) + " " + _s.called["length"]),
            Branch("fluid", self.WORD_NAMES["fluid"], ("fluid",), True, note=lambda _s: f"{GASES[_s.gas].name}, {_s.at_kelvin - _s.per['temperature'][1]:g} {_s.called['temperature']}", told=self._gas),
            Branch("shapes", say("Geometry", "형상"), ("region", "circle", "polygon", *(("cylinder",) if _solid else ()), "drawing", "tilt", "place"), things=True, note=lambda _s: say(f"{len(_s.regions)}", f"{len(_s.regions)}개"),
                   text=say("What is solid. It can be moved and stretched on the picture too.", "단단한 것. 그림에서 끌어 옮기고 늘려도 됩니다.")),
            Branch("edges", say("Sides of the box", "경계"), ("edge",), fixed=SIDES[:6 if _solid else 4], text=say("Choose a side below. + adds a part of one: a wall, or open; a part of a higher pressure is a source.", "아래에서 변을 고릅니다. + 로 구간을 나눠 벽이나 열림을 따로 고르고, 압력이 높은 구간은 유량 공급원이 됩니다.")),
            Branch("wind", self.WORD_NAMES["wind"], ("wind",), True, note=lambda _s: (", ".join(f"{_v:g}" for _v in _s.winds[0]) + " " + _s.called["velocity"]) if _s.winds else say("none", "없음")),
            Branch("heat", say("Heat", "열"), ("temperature", "heater")),
            Branch("motion", say("Motion", "움직임"), ("action", "move", "turn")),
            Branch("grains", self.WORD_NAMES["grains"], ("grains",)),
            Branch("begin", self.WORD_NAMES["begin"], ("begin",), True, note=lambda _s: say("a formula", "식") if callable(_s.start) else _s.start or "still"),
            Branch("mesh", self.WORD_NAMES["mesh"], ("mesh",), True, note=lambda _s: _s.said(_s.side / _s.flow.grid, "length"), told=self._cells),
            Branch("model", self.WORD_NAMES["model"], ("model",), True, note=lambda _s: _s.flow.equation + ", " + (say("Gaussian cells", "가우시안 셀") if _s.by_cells else say("grid", "격자"))),
            COMPUTE,
            Branch("run", self.WORD_NAMES["run"], ("run",), True, note=lambda _s: _s.said(_s.until, "time") if _s.until else say("goes on", "계속")),
            Branch("result", say("Results", "결과"), params=("show", "colors", "most", "graph", "names", "cells"), told=self._numbers),
            Branch("help", say("Words of the script", "스크립트에 쓰는 말"), text=self.GROUPS["words"][1])]

    def fields(self, word, scene):
        _regions = Field("name", say("Which", "무엇을"), "choice", choices=lambda _s: list(dict.fromkeys(_r.name for _r in _s.regions)), quoted=True)
        _x, _y = (Field(_a, say(f"Along {_a}", f"{_a} 범위"), "pair", "length", words=FROM_TO) for _a in "xy")
        _z = (DEPTH,) if "z" in scene.sizes else ()
        _at, _wide = Field("at", say("Middle", "가운데"), "pair", "length", words=XY), Field("diameter", say("Diameter", "지름"), unit="length")
        _warm = Field("kelvin", say("Temperature", "온도"), unit="temperature")
        _of = {
            "units": lambda: [Field(_k, _l, "choice", usual=lambda _s, _k=_k: _s.called[_k], choices=list(SCALES[_k]), quoted=True) for _k, _l in (
                ("length", say("Length", "길이")), ("time", say("Time", "시간")), ("velocity", say("Velocity", "속도")), ("temperature", say("Temperature", "온도")), ("pressure", say("Pressure", "압력")), ("rotation", say("Rotation", "회전")))],
            "size": lambda: [_x, _y, DEPTH._replace(help=say("Empty: two-dimensional", "비우면 2차원"))],
            "fluid": lambda: [Field("gas", say("Gas", "기체"), "choice", usual="air", choices=list(GASES), names=tuple(_g.name for _g in GASES.values())),
                              Field("temperature", say("Temperature", "온도"), unit="temperature", usual=lambda _s: f"{ROOM - _s.per['temperature'][1]:g}"),
                              Field("pressure", say("Pressure", "압력"), unit="pressure", usual=lambda _s: f"{1 / _s.per['pressure']:.6g}")],
            "region": lambda: [NAME, _x, _y, *_z, ROUND],
            "circle": lambda: [NAME, _at, _wide, *_z],
            "polygon": lambda: [NAME, Field("points", say("Points", "꼭짓점"), "text", "length", help="[(x, y), ..]"), *_z, ROUND],
            "cylinder": lambda: [NAME, _at._replace(words=("x", "z")), _wide, _y],
            "drawing": lambda: [NAME, Field("file", say("File", "파일"), "text", quoted=True, help="PNG, SVG"), _x, Field("y", say("Lowest at y", "아래 끝 y"), "text", "length")],
            "tilt": lambda: [_regions, Field("degrees", say("Angle", "각도"), unit="°")],
            "place": lambda: [Field("file", say("File", "파일"), "text", quoted=True), _at._replace(label=say("Moved by", "옮길 만큼"), usual="0\n0")],
            "edge": lambda: [Field("side", "", "text", quoted=True), Field("kind", say("Kind", "종류"), "choice", usual="around", choices=list(KINDS), names=tuple(KINDS.values()), quoted=True),
                             Field("temperature", say("Temperature", "온도"), unit="temperature", help=say("Of the wall, or outside", "벽의, 또는 바깥의 온도")),
                             Field("pressure", say("Pressure outside", "바깥 압력"), unit="pressure", usual=lambda _s: f"{_s.atmospheres / _s.per['pressure']:.6g}"),
                             Field("speed", say("Wind outside", "바깥 바람"), "pair", "velocity", words=XY, alone=True),
                             Field("along", say("Part of the side", "구간"), "pair", "length", words=FROM_TO)],
            "wind": lambda: [Field("speed", say("Velocity", "속도"), "pair", "velocity", words=XY, alone=True)],
            "temperature": lambda: [_regions, _warm],
            "heater": lambda: [NAME, _warm, _x, _y, _at, _wide],
            "action": lambda: [NAME._replace(help=say("Of the part, or of the button", "부품의 이름, 또는 단추에 적힐 이름")), Field("part", say("Part, if another", "움직일 부품"), "text", quoted=True), Field("key", say("Key", "키"), "text", quoted=True), Field("turn", say("Turn by", "회전"), "text", "°"),
                               Field("about", say("Hinge", "경첩"), "pair", "length", words=XY), Field("move", say("Move by", "이동"), "pair", "length", words=XY), Field("over", say("Takes", "걸리는 시간"), unit="time", usual=50), Field("at", say("Begins by itself at", "저절로 시작"), unit="time")],
            "move": lambda: [_regions, Field("velocity", say("Velocity", "속도"), "pair", "velocity", words=XY, alone=True)],
            "turn": lambda: [_regions, Field("turns", say("Turns", "회전수"), unit="rotation")],
            "grains": lambda: [Field("how_many", say("How many, or \"2%\"", "개수, 또는 \"2%\""), "text"), Field("material", say("Material", "재료"), "choice", usual="silica", choices=list(self.Scene.NAMES)[len(GASES):]), _wide,
                               Field("length", say("Length of a rod", "막대 길이"), unit="length"), Field("density", say("Density", "밀도"), unit="kg/m³")],
            "begin": lambda: [Field("how", say("Velocity at first", "처음 속도"), "choice", usual="still", choices=["still", "layers", "random", "taylor-green"], quoted=True)],
            "mesh": lambda: [Field("step", say("Width of a cell", "셀 폭"), unit="length", usual=lambda _s: f"{_s.side / _s.flow.grid:.3g}")],
            "model": lambda: [Field("equation", say("Equation", "방정식"), "choice", usual="field", choices=["field", "newton"], names=(say("motion and heat (field)", "운동과 열의 장방정식"), say("Navier-Stokes", "나비에-스토크스")), quoted=True),
                              Field("compressible", say("Compressible", "압축성"), "switch", usual=True), Field("order", say("Order", "절단 차수"), "choice", usual="2", choices=["2", "3", "4"], help=say("How much of how the velocities of a cell are spread is followed: 2 the heat, 3 its flow too, 4 one more", "셀 안의 속도 분포를 어디까지 따라갈지. 2 는 열, 3 은 열의 흐름까지, 4 는 그 다음까지")),
                              Field("by", say("Solved on", "푸는 방법"), "choice", usual="cells", choices=["cells", "dealt", "grid"], names=(say("Gaussian cells", "가우시안 셀"), say("cells dealt out anew", "스텝마다 다시 나누는 셀"), say("grid (to check by)", "격자 (검산용)")), quoted=True),
                              Field("lean", say("Cells by velocity too", "셀 배정에 속도도"), "switch", usual=False),
                              Field("inner", say("Inner ways of heat", "분자 안 열 방향 수"), usual=lambda _s: _s.flow.inner), Field("bath", say("Heat held from outside", "열을 밖에서 붙듦"), "switch", usual=False),
                              Field("power", say("Stirring", "휘젓는 세기"), usual=0), Field("seed", say("Seed", "난수 씨"), usual=1)],
            "compute": compute,
            "run": lambda: [Field("until", say("Until", "끝 시각"), unit="time")]}
        return _of[word]() if word in _of else []

    def positions(self, word, call):
        if word == "polygon" and call is not None and len(call.args) == 2 and not any(_k.arg == "points" for _k in call.keywords):
            return ["name", "points"]
        return super().positions(word, call)

    def part_of_fixed(self, word, call):
        return any(_k.arg == "along" for _k in call.keywords)

    def part_title(self, title, editor, call):
        _a = next((_k.value for _k in call.keywords if _k.arg == "along"), None)
        return title if _a is None else " ~ ".join(editor.source(_e) for _e in _a.elts) if hasattr(_a, "elts") else editor.source(_a)

    def needs(self, word, scene):
        return {"fluid": {"gas": scene.gas}, "edge": {"kind": '"open"'}, "size": {}}.get(word, {})

    def unit_of(self, unit, scene):
        return scene.called.get(unit, unit)

    def side_note(self, scene, first):
        _of = scene.edges.get(first)
        _axis = {"left": "x", "right": "x", "bottom": "y", "top": "y"}.get(first, "z")
        if _of is None and _axis in scene.sizes and scene.sizes[_axis][1] - scene.sizes[_axis][0] < scene.side * (1 - 1e-9):
            return say("wall", "벽")
        if first in scene.parts_of:
            return say(f"{len(scene.parts_of[first])} part(s), the rest a wall", f"구간 {len(scene.parts_of[first])}개, 나머지 벽") if not _of else KINDS[_of[0]]
        _blown = bool(scene.winds) and not any(_s in scene.edges or _s in scene.parts_of for _s, _a in (("left", "x"), ("right", "x"), ("bottom", "y"), ("top", "y")) if _a == _axis)
        if _of is None and _blown and _axis == ("y" if abs((*scene.winds[0], 0)[1]) > abs(scene.winds[0][0]) else "x"):
            return say("open: the wind goes through", "열림: 바람이 지나감")
        return KINDS[_of[0] if _of else "around"] + ("" if not _of or _of[2] is None else f", {_of[2] / scene.per['pressure']:.4g} {scene.called['pressure']}")

    def fresh(self, word, scene, name):
        """In the middle, of a size that is seen."""
        (_x0, _x1), (_y0, _y1) = scene.sizes["x"], scene.sizes["y"]
        _s = 10.0 ** math.floor(math.log10(min(_x1 - _x0, _y1 - _y0) / 5))
        _s *= max(_k for _k in (1, 2, 5) if _k * _s <= min(_x1 - _x0, _y1 - _y0) / 5)
        _x, _y = round((_x0 + _x1) / 2 / _s) * _s, round((_y0 + _y1) / 2 / _s) * _s
        _n = lambda _v: f"{_v:.6g}"             # noqa: E731
        _part = scene.regions[-1].name if scene.regions else ""
        if word == "edge":                      # name: which side; the longest part of it that nothing is said of
            _low, _high = (_y0, _y1) if name in ("left", "right") else (_x0, _x1)
            _ends = [_low, *(_v for _p, _ in sorted(scene.parts_of.get(name, ()), key=lambda _p: _p[0]) for _v in _p), _high]
            _a, _b = max(zip(_ends[::2], _ends[1::2]), key=lambda _p: _p[1] - _p[0])
            return f'edge("{name}", "open", along=({_n(_a + (_b - _a) / 3)}, {_n(_b - (_b - _a) / 3)}), pressure={_n(1.2 * scene.atmospheres / scene.per["pressure"])})'
        if word in ("temperature", "move", "turn", "tilt", "action") and not _part:
            raise ValueError(say("Put something solid there first (Geometry)", "먼저 형상에 물체를 하나 놓아야 합니다"))
        _hot = _n((600 if scene.at_kelvin < 500 else 2 * scene.at_kelvin) - scene.per["temperature"][1])
        _box = f"x=({_n(_x - _s / 2)}, {_n(_x + _s / 2)}), y=({_n(_y - _s / 2)}, {_n(_y + _s / 2)})"
        return {"region": f'region("{name}", {_box})', "circle": f'circle("{name}", at=({_n(_x)}, {_n(_y)}), diameter={_n(_s)})', "heater": f'heater("{name}", {_hot}, {_box})',
                "polygon": f'polygon("{name}", [({_n(_x - _s / 2)}, {_n(_y - _s / 2)}), ({_n(_x + _s / 2)}, {_n(_y - _s / 2)}), ({_n(_x)}, {_n(_y + _s / 2)})])',
                "cylinder": f'cylinder("{name}", at=({_n(_x)}, {_n(_x)}), diameter={_n(_s)})', "temperature": f'temperature("{_part}", {_hot})', "tilt": f'tilt("{_part}", 10)',
                "action": f'action("{_part}", key="{next((_k for _k in "fghjkl" if all(_a.key != _k for _a in scene.actions)), "")}", turn=-20, over=80)', "move": f'move("{_part}", velocity=(20, 0))', "turn": f'turn("{_part}", 1)',
                "grains": f"grains(50, silica, diameter={_n(_s / 10)})"}.get(word) or re.sub("[‹›]", "", self.Scene.HELP[word].line)

    # ── what follows from it ──

    @staticmethod
    def _sound(scene):
        _g = GASES[scene.gas]
        return math.sqrt((1 + 2 / _g.ways) * _g.constant * scene.at_kelvin)

    def _gas(self, scene):
        _g = GASES[scene.gas]
        return [(say("Density", "밀도"), f"{scene.units.density:.4g}", "kg/m³"), (say("Kinematic viscosity", "동점성"), f"{_g.viscous(scene.at_kelvin, scene.atmospheres) * 1e6:.4g}", "mm²/s"),
                (say("Speed of sound", "소리의 빠르기"), f"{self._sound(scene):.4g}", "m/s"), (say("Mean free path", "평균 자유 행로"), said(self._free(scene), "m"), "")]

    @staticmethod
    def _free(scene):
        _g = GASES[scene.gas]
        return _g.viscous(scene.at_kelvin, scene.atmospheres) * math.sqrt(math.pi / (2 * _g.constant * scene.at_kelvin))

    def _cells(self, scene):
        _n = scene.flow.grid
        _room = math.prod((_b - _a) / scene.side for _a, _b in scene.sizes.values())
        return [(say("Cells", "셀 수"), say("about ", "약 ") + f"{_n ** len(scene.sizes) * _room:.3g}", ""), (say("Along a side", "한 변에"), str(_n), "")]

    def _speed(self, scene):
        _all = [math.hypot(*_w) for _w in (*scene.winds, *scene.moving.values(), *(_e[3] for _e in scene.edges.values() if _e[3]))]
        _open = [_w[2] / scene.atmospheres for _w in (*scene.edges.values(), *(_w for _p in scene.parts_of.values() for _, _w in _p)) if _w[0] == "open" and _w[2]]
        _driven = math.sqrt(2 * GASES[scene.gas].constant * scene.at_kelvin * (max(_open) - min(_open)) / max(_open)) if _open else 0.0       # what the pressures give it
        return max(max(_all, default=0.0) * scene.per["velocity"], _driven)

    @staticmethod
    def _length(scene):
        """What is across the flow: the highest that stands there, or how high the box is."""
        _all = [_r.bounds() for _r in scene.regions]
        _all = [_b[3] - _b[2] for _b in _all if _b[2] is not None]
        return (max(_all) if _all else scene.sizes["y"][1] - scene.sizes["y"][0]) * scene.per["length"]

    def _numbers(self, scene):
        _u, _l = self._speed(scene), self._length(scene)
        _nu, _all = GASES[scene.gas].viscous(scene.at_kelvin, scene.atmospheres), []
        if _u:
            _all += [(say("Reynolds number", "레이놀즈 수"), f"{_u * _l / _nu:.3g}", ""), (say("Mach number", "마하 수"), f"{_u / self._sound(scene):.3g}", "")]
        return [*_all, (say("Knudsen number", "크누센 수"), f"{self._free(scene) / _l:.3g}", ""), (say("Length they are of", "기준 길이"), said(_l, "m"), "")]

    def remarks(self, settings, scene):
        if not scene.sizes:
            return []
        self.scene = scene
        _l, _u, _wide = self._length(scene), self._speed(scene), scene.side / scene.flow.grid * scene.per["length"]
        _all = [(" · ".join(f"{_n} {_v}{' ' + _k if _k else ''}" for _n, _v, _k in (*self._numbers(scene), *self._cells(scene)[:1])) + say(f" · a cell {said(_wide, 'm')}", f" · 셀 폭 {said(_wide, 'm')}"), False)]
        if _l < 6 * _wide:
            _all.append((say(f"Coarse: what stands there is {_l / _wide:.1f} cells high. 8 or more tell its shape (Cells).", f"거칩니다: 놓인 것의 높이가 셀 {_l / _wide:.1f}개입니다. 8개는 넘어야 모양이 드러납니다 (셀)."), True))
        if _u > 0.3 * self._sound(scene) and not scene.flow.gas:
            _all.append((say("So fast a gas is compressed: Equation, Compressible.", "이 속도면 기체가 눌립니다. 방정식에서 압축성을 켜십시오."), True))
        if _u * _wide / GASES[scene.gas].viscous(scene.at_kelvin, scene.atmospheres) > 10:
            _all.append((say("The Reynolds number of one cell is above 10: what is thinner than a cell near the walls is not told.", "셀 하나의 레이놀즈 수가 10을 넘습니다. 벽 가까이의 셀보다 얇은 층은 풀리지 않습니다."), True))
        return _all
