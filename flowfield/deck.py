"""The fluid as a deck: how long the box is, what stands from where to where, how fast the wind is, how warm what is, in µm, m/s and K.

What the script says becomes the scene and the settings of the equation (scene.py, model.py). The gas settles the scale: with the heat
fixed at HEAT, a velocity of 1 is sqrt(R T / HEAT), and the diffusion and damping coefficients follow from the length of the box."""
import dataclasses
import math
import types

import numpy as np
from m00nny_utils.simulator import program
from m00nny_utils.simulator.deck import Deck, DeckError
from m00nny_utils.simulator.program import Example, Simulator, Tool
from m00nny_utils.simulator.scene import Item
from m00nny_utils.util.params import param
from m00nny_utils.util.units import said
from m00nny_utils.util.words import say

from . import glyphs, model
from .fluid import Fluid
from .fluid import Settings as FluidSettings
from .grains import Kind
from .model import VIEWS, Flowfield, ProgramSettings, Story
from .scene import SIDE, STARTS, Scene
from .units import GASES, Units

DENSITY = {"silica": 2200.0, "gold": 19300.0, "silver": 10490.0, "cnt": 1400.0, "cdse": 5820.0, "cds": 4830.0, "zns": 4090.0, "alumina": 3950.0, "polymer": 1200.0, "cmc": 1590.0,
           "pvp": 1200.0, "water": 997.0}       # kg/m^3, of the bulk; a thread of tubes is taken as 1400
HEAT = 2.0                                      # the variance of the velocities in the numbers of the equation
GRIDS = FluidSettings.__dataclass_fields__["grid"].metadata["choices"]

_TOP = say("# µm, m/s, K. Ctrl+Enter runs it.\n", "# 단위 µm, m/s, K. Ctrl+Enter 로 실행\n")
EXAMPLES = {_k: Example(_n, _t and _TOP + _t, glyphs.example(_g)) for _k, _g, _n, _t in (
    ("ball", "ball", say("cylinder", "원기둥"), """size(x=60, y=60)
fluid(air)

circle("post", at=(15, 30.6), diameter=7.6)

wind(200)
"""),
    ("neck", "pipe", say("neck of a channel", "관의 좁은 목"), """size(x=60, y=32)             """ + say("# lower than long: a channel between walls", "# 길이보다 낮으면 위아래가 벽인 관") + """
fluid(air)

region("below", x=(20, 28), y=(0, 10), round=3)
region("above", x=(20, 28), y=(22, 32), round=3)

wind(100)
"""),
    ("flap", "paddle", say("wing and flap", "날개와 플랩"), """size(x=100, y=100)
fluid(air)
mesh(0.6)

polygon("wing", [(20, 50), (26, 53.5), (36, 54), (52, 51), (52, 49.5), (30, 48.5)], round=0.8)
polygon("flap", [(53.5, 50.5), (66, 48.5), (54, 48.5)], round=0.4)
tilt("flap", -20)

wind(200)
"""),
    ("paddle", "paddle", say("turning blade", "도는 날개"), """size(x=60, y=60)
fluid(air)

region("blade", x=(15.7, 44.3), y=(28.3, 31.7))
turn("blade", 3.5)           """ + say("# turns in a µs, against the clock", "# µs 에 몇 바퀴, 반시계 방향") + """
"""),
    ("heater", "heater", say("hot wire", "뜨거운 선"), """size(x=60, y=60)
fluid(air)

circle("wire", at=(15, 30), diameter=5)
temperature("wire", 600)

wind(100)
"""),
    ("dust", "ink", say("dust in a neck", "목을 지나는 먼지"), """size(x=60, y=32)
fluid(air)

region("below", x=(20, 28), y=(0, 9), round=3)
region("above", x=(20, 28), y=(23, 32), round=3)
grains(120, silica, diameter=1.2)      """ + say("# balls", "# 공") + """

wind(100)
"""),
    ("layers", "layers", say("layers", "스치는 층"), """size(x=60, y=60)
fluid(air)

begin(lambda x, y: (200 * np.tanh(4 * np.sin(2*pi * y / 60)), 10 * np.sin(2*pi * x / 60)))
"""),
    ("own", "own", say("mine", "내 것"), ""))}
TOOLS = {"select": Tool(say("select", "선택"), glyphs.standard("select")), **{_k: Simulator.TOOLS[_k] for _k in ("line", "circle", "box")}, "circle": Tool(say("circle", "원")), "erase": Simulator.TOOLS["erase"]}
GROUPS = {
    "script": (say("Script", "스크립트"), ""),
    "result": (say("Result", "결과"), say("What the curve under the picture is.", "그림 아래 곡선으로 무엇을 볼지.")),
    "words": (say("Words", "쓰는 말"), "\n\n".join((
        "size(x=60, y=60)\n" + say("The box, µm; what leaves on one side comes in on the other. A box that is lower than long has walls below and above. With z=60 it is three-dimensional.", "계산할 크기, µm. 한쪽으로 나가면 반대쪽에서 들어옵니다. 길이보다 낮으면 위아래가 벽입니다. z=60 까지 주면 3차원."),
        "fluid(air)\nfluid(argon, temperature=500, pressure=0.2)\n" + ", ".join(GASES) + say(". K and atmospheres, 300 and 1 where not said: density, viscosity and the speed of sound follow.", ". K 와 기압, 적지 않으면 300 과 1. 밀도, 점성, 소리의 빠르기가 여기서 나옵니다."),
        'region("wall", x=(0, 60), y=(0, 5), round=1)\ncircle("post", at=(15, 30), diameter=8)\npolygon("wing", [(20,50), (50,52), (50,49)])\ndrawing("mark", file="wing.svg", x=(20, 60), y=40)\n' + say("What is solid: from where to where.", "단단한 것. 어디부터 어디까지."),
        'tilt("wing", -8)\nmove("post", velocity=(50, 0))\nturn("blade", 3.5)\n' + say("Tilted by degrees; moving, m/s; turning, turns in a µs.", "기울임(도), 움직임(m/s), 회전(µs 에 몇 바퀴)."),
        "wind(200)\nwind((200, 20))\n" + say("What comes in, m/s.", "들어오는 바람, m/s."),
        'temperature("wire", 600)\nheater("spot", 900, x=(10, 14), y=(28, 32))\n' + say("K, of a solid, or of a place that the fluid passes.", "K. 물체의 온도, 또는 유체가 지나가는 데우는 자리."),
        'grains(120, silica, diameter=1.2)\ngrains("2%", cnt, diameter=0.5, length=5)\ngrains(50, 2500, diameter=2)\n' + say("Balls, or rods where they have a length: how many or what part, of what (or its density, kg/m³), µm. ", "공, length 를 주면 막대. 개수나 채운 비율, 재료(또는 밀도 kg/m³), µm. ") + ", ".join(DENSITY),
        'begin("random")\nbegin(lambda x, y: (100*np.sin(2*pi*y/60), 0*x))\n' + say("The velocity at the beginning: still, layers, random, taylor-green, or m/s at each place.", "처음 속도: still, layers, random, taylor-green, 또는 자리마다의 m/s."),
        'mesh(0.5)\nrun(until=500)\n' + say("The cell, µm; the end, ns.", "칸의 크기 µm, 끝 시각 ns."),
        'model("field", order=2, compressible=True)\n' + say('The equation: "field" or "newton" (Navier-Stokes); order 2, 3, 4; inner: directions of heat within a molecule, those of the gas where not said.', '방정식: "field" 또는 "newton"(나비에-스토크스). order 2, 3, 4. inner: 분자 안의 열 방향 수, 적지 않으면 그 기체의 값.'),
        say("The rest is Python: for, if, def, np, math.", "나머지는 파이썬 그대로: for, if, def, np, math."))))}


class Built(Scene):
    """The scene a deck means. Its bodies are asked where they are in µm."""

    def __init__(self, deck, unit):
        super().__init__("")
        self.deck, self.ell = deck, unit
        self._corner = [deck.sizes["x"][0], deck.sizes["y"][0], deck.sizes.get("z", (0, 0))[0]]
        self.bodies = {}
        self.speed = None                       # the deck's velocity at the beginning

    def put(self, kind, region, lead=(), **given):
        _b = region.bounds()
        _whole = [self.deck.sizes[_a] if _a in self.deck.sizes else (0.0, 0.0) for _a in "xyz"]
        _middle = [(_b[2 * _i] + _b[2 * _i + 1]) / 2 if _b[2 * _i] is not None else sum(_whole[_i]) / 2 for _i in range(3)]
        given["at"] = [(_m - _c) / self.ell for _m, _c in zip(_middle, self._corner)]
        _item = Item(kind, "circle" if region.circle and not region.stands else "region", len(self.items), given, tuple(lead))
        self.bodies[_item.line] = region, _middle
        self.items.append(_item)

    def _inside(self, item, places, time):
        _region, _middle = self.bodies[item.line]
        _p = self._from_centre(item, places, time)
        _angle = item.given.get("turning", 0) * time
        if _angle:
            _c, _s = math.cos(_angle), math.sin(_angle)
            _p[0], _p[1] = _c * _p[0] + _s * _p[1], _c * _p[1] - _s * _p[0]
        _p = [_x * self.ell + _m for _x, _m in zip(_p, _middle)]
        return _region.depth(*_p) > 0

    def begin(self, places, usual):
        if self.speed is None:
            return super().begin(places, usual)
        return self.speed(places)


class FlowDeck(Deck):
    """After it has run: flow (the settings of the equation), scene, units, ell (µm of a length of 1), high (what part of the square the box is)."""
    WORDS = (*Deck.WORDS, "fluid", "wind", "temperature", "heater", "move", "turn", "grains", "begin", "mesh", "run", "model")
    NAMES = {**{_g: _g for _g in GASES}, **{_m: _m for _m in DENSITY}}
    PLAIN = "solid"
    LOW, SIDE = 0.0, SIDE

    def __init__(self, *_, **__):
        self.at_kelvin, self.atmospheres = 300.0, 1.0
        self.gas, self.winds, self.warm, self.heaters, self.moving, self.turning, self.sown = "air", [], {}, [], {}, {}, []
        self.start, self.step, self.until, self.how = None, None, None, {}
        super().__init__(*_, **__)

    # ── what a script says ──

    def size(self, x, y=None, z=None):
        super().size(x, x if y is None else y, z)

    def things(self):
        return [*self.regions, *(_r for _r, _ in self.heaters)]

    def fluid(self, gas, temperature=300.0, pressure=1.0):
        if gas not in GASES:
            raise DeckError(say("a fluid is one of ", "유체는 이 중 하나입니다: ") + ", ".join(GASES))
        if not 100 <= temperature <= 3000 or not pressure > 0:
            raise DeckError(say("a gas is of 100 to 3000 K and a pressure above 0", "기체는 100 ~ 3000 K, 압력은 0보다 커야 합니다"))
        self.gas, self.at_kelvin, self.atmospheres = gas, float(temperature), float(pressure)

    def polygon(self, name, material=None, points=(), z=None, round=0.0):
        if isinstance(material, (list, tuple, np.ndarray)):     # there is but one material: the points may come right after the name
            material, points = None, material
        super().polygon(name, material, points, z, round)

    def wind(self, speed):
        _v = tuple(map(float, speed)) if isinstance(speed, (tuple, list)) else (float(speed),)
        if not any(_v) or len(_v) > 3:
            raise DeckError(say("a wind has a speed, m/s: wind(200) or wind((200, 20))", "바람에는 속도가 있어야 합니다, m/s: wind(200) 또는 wind((200, 20))"))
        self.winds.append(_v)

    def temperature(self, name, kelvin):
        self.named(name)
        self.warm[name] = self._kelvin(kelvin)

    def heater(self, name, kelvin, x=None, y=None, z=None, at=None, diameter=None, round=0.0):
        """A place that is held warm, and that the fluid passes."""
        _solid, self.regions = self.regions, []
        if at is not None:
            self.circle(name, None, at, diameter or 1.0, z)
        else:
            self.region(name, None, x, y, z, round)
        self.heaters.append((self.regions[0], self._kelvin(kelvin)))
        self.regions = _solid

    @staticmethod
    def _kelvin(value):
        if not value > 0:
            raise DeckError(say("a temperature is above 0 K", "온도는 0 K 보다 높아야 합니다"))
        return float(value)

    def move(self, name, velocity):
        self.named(name)
        self.moving[name] = tuple(map(float, velocity)) if isinstance(velocity, (tuple, list)) else (float(velocity),)

    def turn(self, name, turns):
        self.named(name)
        self.turning[name] = float(turns)

    def grains(self, how_many, material="silica", diameter=None, length=None, density=None):
        if density is None:
            density = DENSITY.get(material) if isinstance(material, str) else material
        if density is None or diameter is None:
            raise DeckError(say("as in: grains(120, silica, diameter=1.2); there are ", "이렇게 씁니다: grains(120, silica, diameter=1.2). 있는 재료: ") + ", ".join(DENSITY))
        if not diameter > 0 or not density > 0 or (length is not None and length < 2 * diameter):
            raise DeckError(say("a diameter and a density are above 0, and a rod is at least twice as long as wide", "지름과 밀도는 0보다 크고, 막대의 길이는 굵기의 두 배 이상입니다"))
        _part = float(how_many[:-1]) / 100 if isinstance(how_many, str) and how_many.endswith("%") else None
        if _part is not None and not 0 < _part <= 0.4:
            raise DeckError(say("grains fill 40% at most", "입자는 40% 까지입니다"))
        self.sown.append((0 if _part else int(how_many), _part or 0.0, float(diameter), length and float(length), float(density)))

    def begin(self, how):
        if not callable(how) and how not in STARTS:
            raise DeckError(say("begin with one of ", "begin 에는 이 중 하나를 씁니다: ") + ", ".join(STARTS) + ", lambda x, y: (u, v)")
        self.start = how

    def mesh(self, step):
        if not step > 0:
            raise DeckError(say("a step is above 0", "칸의 크기는 0보다 커야 합니다"))
        self.step = float(step)

    def run(self, until):
        if not until > 0:
            raise DeckError(say("the end is above 0 ns", "끝 시각은 0 ns 보다 뒤입니다"))
        self.until = float(until)

    def model(self, equation="field", order=2, compressible=True, inner=None, bath=False, power=0.0, seed=1):
        if equation not in ("field", "newton") or order not in (2, 3, 4) or (inner is not None and inner not in range(6)):
            raise DeckError(say('as in: model("field", order=3); "newton" is Navier-Stokes, order is 2, 3 or 4, inner 0 .. 5', '이렇게 씁니다: model("field", order=3). "newton" 은 나비에-스토크스, order 는 2, 3, 4, inner 는 0 .. 5'))
        self.how = {"equation": equation, "order": order, "gas": bool(compressible), **({} if inner is None else {"inner": inner}), "bath": bool(bath), "power": float(power), "seed": int(seed)}

    # ── what it means ──

    def done(self):
        if not self.text.strip():
            return
        if not self.sizes:
            raise DeckError(say("the size is missing: size(x=60, y=60)", "크기가 없습니다: size(x=60, y=60)"))
        _long = {_a: _b - _a0 for _a, (_a0, _b) in self.sizes.items()}
        _side = max(_long["x"], _long["y"])
        if "z" in _long and len(set(_long.values())) > 1:
            raise DeckError(say("in three dimensions the box is a cube: x, y and z are equally long", "3차원에서는 정육면체입니다: x, y, z 의 길이가 같아야 합니다"))
        if "z" not in _long and any(_r.stands or _r.along for _r in self.regions):
            raise DeckError(say("a cylinder, or a region with z, needs z in size(..)", "cylinder 나 z 가 있는 영역에는 size(..) 에도 z 가 있어야 합니다"))
        self.side, self.ell = _side, _side / SIDE
        _gas = GASES[self.gas]
        _speed = math.sqrt(_gas.constant * self.at_kelvin / HEAT)
        _diffusion = _gas.viscous(self.at_kelvin, self.atmospheres) / (self.ell * 1e-6 * _speed)
        _usual, _most = (128, 512) if "z" not in _long else (64, 128)
        _wanted = _side / self.step if self.step else _usual
        _grid = next((_g for _g in GRIDS if _g >= _wanted - 1e-6), None)
        if _grid is None or _grid > _most:
            raise DeckError(say(f"so small a cell makes {_wanted:.0f} along a side; {_most} is the most here, a cell of {_side / _most:.3g} µm", f"칸이 너무 작아 한 변에 {_wanted:.0f}개가 됩니다. 여기서는 {_most}개까지, 칸 {_side / _most:.3g} µm 까지입니다"))
        self.flow = ProgramSettings(medium=self.gas, dimensions=len(_long), grid=_grid, diffusion=_diffusion, damping=HEAT / _diffusion, temperature=self.at_kelvin, pressure=self.atmospheres, **{"inner": _gas.ways - len(_long)} | self.how)
        self.units = Units(self.gas, self.flow.damping, self.flow.diffusion, self.at_kelvin, self.atmospheres)
        self.scene = self._scene()

    def _scene(self):
        _s, _u = Built(self, self.ell), self.units
        _v = lambda _w: tuple(_x / _u.velocity for _x in _w)        # noqa: E731
        for _w in self.winds:
            _s.items.append(Item("wind", line=len(_s.items), lead=_v(_w)))
        for _a, _b in (("y", "x"), ("x", "y")):                     # beside a narrow box it is solid
            _low, _high = self.sizes[_a]
            if _high - _low < self.side * (1 - 1e-9):
                if self.side - (_high - _low) < 6 * self.side / self.flow.grid:
                    raise DeckError(say(f"{_a} is so nearly as long as {_b} that no wall fits beside it; make them equal, or {_a} shorter", f"{_a} 가 {_b} 와 거의 같아 벽이 들어갈 자리가 없습니다. 같게 하거나 더 짧게 하십시오"))
                _s.items.append(Item("wall", "beside", len(_s.items), {"at": [math.pi] * 3}))
                _s.bodies[_s.items[-1].line] = types.SimpleNamespace(depth=lambda x, y, z=None, _k=_a == "y", _h=_high: (y if _k else x) - _h), [_c + self.side / 2 for _c in _s._corner]
        for _r in self.regions:
            _given = {}
            if _r.name in self.warm:
                _given["heat"] = self.warm[_r.name] / _u.warmth
            if _r.name in self.moving:
                _given["moving"] = _v(self.moving[_r.name])
            if _r.name in self.turning:
                _given["turning"] = self.turning[_r.name] * 2 * math.pi * 1e6 * _u.time
            _s.put("wall", _r, **_given)
        for _r, _t in self.heaters:
            _s.put("heat", _r, (_t / _u.warmth,))
        for _count, _part, _wide, _tall, _density in self.sown:
            _size = (_wide / self.ell,) if _tall is None else (_tall / self.ell, _wide / self.ell)
            _s.grains = (*_s.grains, Kind("ball" if _tall is None else "rod", _count, _part, _size, _density / _u.density))
        if callable(self.start):
            def speed(places):
                _p = [_x * self.ell + _c for _x, _c in zip(places, _s._corner)]
                _all = self.start(*_p)
                _all = [np.broadcast_to(np.asarray(_a, float), _p[0].shape) / _u.velocity for _a in _all]
                return np.stack([*_all, *[np.zeros(_p[0].shape)] * (len(places) - len(_all))])
            _s.speed = speed
        else:
            _s.start = self.start or "still"
        return _s


@dataclasses.dataclass
class Settings:
    example: str = param("own", choices=tuple(EXAMPLES), names=[_e.name for _e in EXAMPLES.values()], group="script", label=say("Begin with", "예"), help="A script to begin with")
    file: bool = param(False, button=True, group="script", label=say("Open ..", "열기 .."), help="A .py file; the window follows it when it is saved in another editor")
    save: bool = param(False, button=True, group="script", label=say("Save", "저장"), help="Beside where the program was started, under a name that is not taken")
    scene: str = program.script()
    show: str = program.look_at(VIEWS)
    pause: bool = program.pause()
    again: bool = program.again()
    tool: str = param("select", choices=tuple(TOOLS), names=[_t.name for _t in TOOLS.values()], tiles=True, glyph=lambda _c: TOOLS[_c].glyph or glyphs.standard(_c), group="bar", label=say("A drag", "끌면"),
                      help="What a drag on the picture puts there, as a line of the script")
    names: bool = param(True, group="result", label=say("Names", "이름"))
    graph: str = param("energy", choices=("energy", "information", "grains"), names=[say("energy", "에너지"), say("information", "정보량"), say("rods in line", "막대의 정렬")], group="result", label=say("Curve", "아래 곡선"), help="What is drawn against time")


@dataclasses.dataclass
class Shown(Story):
    deck: FlowDeck


class FlowProgram(Simulator):
    NAME, TITLE = "flowfield", say("A fluid of motion and heat", "운동과 열의 유체")
    DESCRIPTION = "A fluid written as a deck (size, region, wind): its mean velocity and its heat tensor, which trade with each other."
    X_LABEL, Y_LABEL = Flowfield.X_LABEL, Flowfield.Y_LABEL
    EXAMPLES, VIEWS, TOOLS, GROUPS, FIRST, SCRIPT, PANEL = EXAMPLES, VIEWS, TOOLS, GROUPS, "ball", ".py", 520
    Settings, Scene = Settings, FlowDeck
    LOOKS = Simulator.LOOKS | {"graph", "names"}
    SIZE = 1480, 960
    usual = 10.0                                # the end where the script gives none, in times of the equation

    def __init__(self):
        self.old = Flowfield()

    def window(self, settings):
        self.usual = 200.0                      # someone looks on
        return super().window(settings)

    def _of(self, state, settings):
        return dataclasses.replace(state.deck.flow, show=settings.show, graph=settings.graph)

    def play(self, settings, scene, before):
        if not scene.sizes:
            raise DeckError(say("nothing is written yet: size(x=.., y=..), region(..), wind(..)", "아직 적힌 것이 없습니다: size(x=.., y=..), region(..), wind(..)"))
        _until = scene.until * 1e-9 / scene.units.time if scene.until else self.usual
        if before is None or before.deck.text != scene.text:        # another script is another run
            _fluid = Fluid(scene.flow, scene=scene.scene)
            before = Shown(_fluid, [_fluid.measure()], scene)
        yield before, 0.0
        _fluid = before.fluid
        while _fluid.time < _until - 1e-9:
            _next = min(_until, _fluid.time + model.PART)
            _passed = _next - _fluid.time
            _fluid.advance(_next)
            before.rows.append(_fluid.measure())
            yield before, _passed

    def fineness(self, settings):
        return (3,)

    def unit(self, state, settings):
        return "µm", 1.0

    def span(self, state, settings):
        return (0.0, 1.0, 0.0, 1.0) if state is None else (*state.deck.sizes["x"], *state.deck.sizes["y"])

    def picture(self, state, settings, fine):
        _p = self.old.picture(state, self._of(state, settings), fine)
        _x, _y = (max(2, round(_p.shape[0] * (_b - _a) / state.deck.side)) for _a, _b in (state.deck.sizes[_n] for _n in "xy"))
        return _p[:_y, :_x]

    def view(self, state, settings):
        return self.old.view(state, self._of(state, settings))

    def axes(self, settings):
        return say("Time (ns)", "시간 (ns)"), self.old.axes(ProgramSettings(graph=settings.graph))[1]

    def curves(self, state, settings):
        _units, _all = state.deck.units, model.curves(state.rows, settings.graph)
        _high = _units.pressure / 1000 if settings.graph == "energy" else 1.0
        return [(_t * _units.time * 1e9, _y * _high, _n) for _t, _y, _n in _all]

    def flow(self, state, settings):
        return self.old.flow(state, settings)

    def _um(self, segments, deck):
        _a = np.array(segments, float)
        _a[:, [0, 2]] = _a[:, [0, 2]] * deck.ell + deck.sizes["x"][0]
        _a[:, [1, 3]] = _a[:, [1, 3]] * deck.ell + deck.sizes["y"][0]
        return _a[(_a[:, [0, 2]] <= deck.sizes["x"][1]).all(1) & (_a[:, [1, 3]] <= deck.sizes["y"][1]).all(1)]

    def specks(self, segments, state):
        return self._um(segments, state.deck)

    def outlines(self, state, settings):
        _lines = self.old.outlines(state, settings)
        return None if _lines is None else self._um(_lines, state.deck)

    def labels(self, state, settings):
        if state is None or not settings.names:
            return []
        _d, _all = state.deck, []
        for _r, _t in ((_r, _d.warm.get(_r.name)) for _r in _d.regions):
            if _r.name not in _d.moving:
                _b = _r.bounds()
                _all.append(((_b[0] + _b[1]) / 2, (_b[2] + _b[3]) / 2, _r.name + (f"  {_t:g} K" if _t else "")))
        for _r, _t in _d.heaters:
            _b = _r.bounds()
            _all.append(((_b[0] + _b[1]) / 2, (_b[2] + _b[3]) / 2, f"{_r.name}  {_t:g} K"))
        _w, (_x0, _x1), (_y0, _y1) = _d.winds, _d.sizes["x"], _d.sizes["y"]
        if _w:
            _all.append((_x0 + 0.13 * (_x1 - _x0), _y0 + 0.12 * (_y1 - _y0), say("wind ", "바람 ") + ", ".join(f"{_v:g}" for _v in _w[0]) + " m/s"))
        return _all

    def report(self, state, settings):
        _d, _u = state.deck, state.deck.units
        _fast = float(np.sqrt((state.fluid.fields()[0] ** 2).sum(0)).max()) * _u.velocity
        _line = say(f"{said(state.time * _u.time, 's')}. {_u.gas.name} {_d.at_kelvin:g} K, {_d.flow.grid} cells of {_d.side / _d.flow.grid:.3g} µm along a side. Fastest {_fast:.3g} m/s.",
                    f"{said(state.time * _u.time, 's')}. {_u.gas.name} {_d.at_kelvin:g} K, 한 변에 {_d.flow.grid}칸, 한 칸 {_d.side / _d.flow.grid:.3g} µm. 가장 빠른 곳 {_fast:.3g} m/s.")
        _broken = state.rows[-1]["broken"]
        return _line + (say(f" Theta is no variance at {100 * _broken:.2g} % of the places", f" Θ 가 분산이 아닌 자리 {100 * _broken:.2g} %") if _broken else "")

    def summary(self, group, infos, settings):
        return super().summary(group, infos, settings) if group == "result" else ""

    def table(self, state, settings, scene):
        return self.old.table(state, settings, scene)

    def code(self, tool, a, b, scene):
        return scene.code(tool, a, b) if scene.sizes else None

    def erased(self, scene, state, settings, x, y):
        return scene.at(x, y)

    def line_for(self, path):
        return None
