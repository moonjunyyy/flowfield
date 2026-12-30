"""The fluid as a deck: how long the box is, what stands from where to where, how fast the wind is, how warm what is, in µm, m/s and K.

What the script says becomes the scene and the settings of the equation (scene.py, model.py). The gas settles the scale: with the heat
fixed at HEAT, a velocity of 1 is sqrt(R T / HEAT), and the diffusion and damping coefficients follow from the length of the box."""
import dataclasses
import math
import types

import numpy as np
from m00nny_utils.simulator import program
from m00nny_utils.simulator.action import Motion
from m00nny_utils.simulator.deck import Deck, DeckError
from m00nny_utils.simulator.help import Help
from m00nny_utils.simulator.program import Example, Simulator, Tool
from m00nny_utils.simulator.sweep import Measure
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

wind(200)

""" + say("# press F: down 30 degrees in 80 ns, and back at the next press", "# F 키: 80 ns 에 걸쳐 30도 내리고, 다시 누르면 접는다") + """
action("flap", key="f", turn=-30, about=(53.5, 49.5), over=80)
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
        'action("flap", key="f", turn=-30, about=(53.5, 49.5), over=80)\naction("up", ["a", "b"], key="u", move=(0, 5), at=200)\n' + say("A part that moves at a key or a button, and back at the next press: degrees about a hinge, or µm; over: ns that it takes; at: ns when it begins by itself. turn and move may be functions of the time: turn=lambda t: 20*sin(t/50).", "키나 단추로 움직이고 다시 누르면 돌아오는 부품: 경첩 둘레로 몇 도, 또는 몇 µm. over 는 걸리는 ns, at 은 저절로 시작하는 ns. turn 과 move 는 시간의 함수도 됩니다: turn=lambda t: 20*sin(t/50)."),
        "wind(200)\nwind((200, 20))\n" + say("What comes in, m/s.", "들어오는 바람, m/s."),
        'edge("all", "open")\nedge("top", "wall", temperature=350)\nedge("right", "open", pressure=1.2, temperature=300)\n' + say("The sides of the box: a wall throws back, an open side draws what comes near to what is outside; where nothing is said it goes on at the other side.", "상자의 변: wall 은 되돌리고, open 은 가까이 온 것을 바깥의 압력과 온도로 끌어당깁니다. 적지 않은 변은 반대쪽으로 이어집니다."),
        'temperature("wire", 600)\nheater("spot", 900, x=(10, 14), y=(28, 32))\n' + say("K, of a solid, or of a place that the fluid passes.", "K. 물체의 온도, 또는 유체가 지나가는 데우는 자리."),
        'grains(120, silica, diameter=1.2)\ngrains("2%", cnt, diameter=0.5, length=5)\ngrains(50, 2500, diameter=2)\n' + say("Balls, or rods where they have a length: how many or what part, of what (or its density, kg/m³), µm. ", "공, length 를 주면 막대. 개수나 채운 비율, 재료(또는 밀도 kg/m³), µm. ") + ", ".join(DENSITY),
        'begin("random")\nbegin(lambda x, y: (100*np.sin(2*pi*y/60), 0*x))\n' + say("The velocity at the beginning: still, layers, random, taylor-green, or m/s at each place.", "처음 속도: still, layers, random, taylor-green, 또는 자리마다의 m/s."),
        'mesh(0.5)\nrun(until=500)\n' + say("How wide a cell is, µm; the end, ns.", "셀 하나의 폭 µm, 끝 시각 ns."),
        'model("field", order=2, compressible=True)\n' + say('The equation: "field" or "newton" (Navier-Stokes); order 2, 3, 4; inner: directions of heat within a molecule, those of the gas where not said.', '방정식: "field" 또는 "newton"(나비에-스토크스). order 2, 3, 4. inner: 분자 안의 열 방향 수, 적지 않으면 그 기체의 값.'),
        say("The rest is Python: for, if, def, np, math.", "나머지는 파이썬 그대로: for, if, def, np, math."))))}


EDGES = {"left": (0, True), "right": (0, False), "bottom": (1, True), "top": (1, False), "front": (2, True), "back": (2, False)}      # axis, and whether it is where that begins


class Built(Scene):
    """The scene a deck means. Its bodies are asked where they are in µm."""

    def __init__(self, deck, unit):
        super().__init__("")
        self.deck, self.ell = deck, unit
        self._corner = [deck.sizes["x"][0], deck.sizes["y"][0], deck.sizes.get("z", (0, 0))[0]]
        self.bodies = {}
        self.speed = None                       # the deck's velocity at the beginning
        self._posed = {}                        # of what moves at a key, where it was the last time
        self.motions = {_a.name: Motion(_a, 1e-9 / deck.units.time) for _a in deck.actions}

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
        for _motion in reversed(self._of(_region)):                 # back to where the script has it
            _turn, _dx, _dy = _motion.pose(time)
            _hx, _hy = _motion.action.about or _middle[:2]
            _c, _s = math.cos(math.radians(_turn)), math.sin(math.radians(_turn))
            _x, _y = _p[0] - _hx - _dx, _p[1] - _hy - _dy
            _p[0], _p[1] = _c * _x + _s * _y + _hx, _c * _y - _s * _x + _hy
        return _region.depth(*_p) > 0

    def share(self, item, places, time):
        _all = self._of(self.bodies[item.line][0]) if self.motions and item.line in self.bodies else []
        if _all:                                # what was known of it is of another place
            _pose = tuple(_m.pose(time) for _m in _all)
            if self._posed.get(item.line, _pose) != _pose:
                for _k in [_k for _k in self._shares if _k[0] == item.line]:
                    del self._shares[_k]
            self._posed[item.line] = _pose
        return super().share(item, places, time)

    def _of(self, region):
        """The motions of a part, in the order of the script."""
        _name = getattr(region, "name", None)
        return [_m for _m in self.motions.values() if _name in _m.action.parts]

    def goes(self, item):
        return super().goes(item) or (item.line in self.bodies and bool(self._of(self.bodies[item.line][0])))

    def placed(self, item, point, time):
        _p = super().placed(item, point, time)
        if item.line not in self.bodies:
            return _p
        _region, _middle = self.bodies[item.line]
        _x, _y = (_p[_i] * self.ell + self._corner[_i] for _i in (0, 1))
        for _motion in self._of(_region):
            _turn, _dx, _dy = _motion.pose(time)
            _hx, _hy = _motion.action.about or _middle[:2]
            _c, _s = math.cos(math.radians(_turn)), math.sin(math.radians(_turn))
            _x, _y = _hx + _dx + _c * (_x - _hx) - _s * (_y - _hy), _hy + _dy + _s * (_x - _hx) + _c * (_y - _hy)
        return np.array([(_x - self._corner[0]) / self.ell, (_y - self._corner[1]) / self.ell])

    def _moved(self, item, places, time):
        _v = super()._moved(item, places, time)
        if not self.motions or item.line not in self.bodies:
            return _v
        _region, _middle = self.bodies[item.line]
        _all = [_m for _m in self._of(_region) if _m.moving(time)]
        if not _all:
            return _v
        _p = self._from_centre(item, places, time)
        _x, _y = _p[0] * self.ell + _middle[0], _p[1] * self.ell + _middle[1]
        for _motion in _all:
            (_, _dx, _dy), (_turn, _vx, _vy) = _motion.pose(time), _motion.rate(time)
            _hx, _hy = _motion.action.about or _middle[:2]
            _w = math.radians(_turn)
            _v[0] += (_vx - _w * (_y - _hy - _dy)) / self.ell
            _v[1] += (_vy + _w * (_x - _hx - _dx)) / self.ell
        return _v

    def holds(self, places, heat, time=0.0, walls=True):
        for _m in self.motions.values():
            _m.step(time)
        return super().holds(places, heat, time, walls)

    def moves(self):
        return super().moves() or bool(self.motions)

    def quick(self, time):
        """No longer than this until it is asked again where things are."""
        return min((_m.over / 40 if not _m.free else 0.5 * _m.unit for _m in self.motions.values() if _m.moving(time)), default=math.inf)

    def now(self, region, time):
        """Where the middle of a part is, µm."""
        _b = region.bounds()
        _x, _y = _mx, _my = (_b[0] + _b[1]) / 2, (_b[2] + _b[3]) / 2
        for _motion in self._of(region):
            _turn, _dx, _dy = _motion.pose(time)
            _hx, _hy = _motion.action.about or (_mx, _my)
            _c, _s = math.cos(math.radians(_turn)), math.sin(math.radians(_turn))
            _x, _y = _hx + _dx + _c * (_x - _hx) - _s * (_y - _hy), _hy + _dy + _s * (_x - _hx) + _c * (_y - _hy)
        return _x, _y

    def begin(self, places, usual):
        if self.speed is None:
            return super().begin(places, usual)
        return self.speed(places)


class FlowDeck(Deck):
    """After it has run: flow (the settings of the equation), scene, units, ell (µm of a length of 1), high (what part of the square the box is)."""
    WORDS = (*Deck.WORDS, "fluid", "wind", "edge", "temperature", "heater", "move", "turn", "grains", "begin", "mesh", "run", "model", "action")
    NAMES = {**{_g: _g for _g in GASES}, **{_m: _m for _m in DENSITY}}
    PLAIN = "solid"
    LOW, SIDE = 0.0, SIDE
    HELP = {
        "size": Help("size(x=‹60›, y=‹60›)", say("The box, µm. What leaves on one side comes in on the other; one that is lower than long is a channel.", "계산할 크기, µm. 한쪽으로 나가면 반대쪽에서 들어오고, 길이보다 낮으면 위아래가 벽입니다."), x=say("µm, or (from, to)", "µm, 또는 (어디부터, 어디까지)"), y=say("µm, or (from, to)", "µm, 또는 (어디부터, 어디까지)"), z=say("µm; with it three-dimensional", "µm. 주면 3차원")),
        "region": Help('region("‹wall›", x=(‹0›, ‹10›), y=(‹0›, ‹5›))', say("Something solid, from where to where, µm.", "단단한 것. 어디부터 어디까지, µm."), name=say("a name in quotation marks", "따옴표로 이름"), x=say("(from, to); left out: all of it", "(어디부터, 어디까지). 빼면 끝까지"), y=say("(from, to)", "(어디부터, 어디까지)"), z=say("(from, to)", "(어디부터, 어디까지)"), round=say("the radius of its corners, µm", "모서리의 반지름, µm")),
        "circle": Help('circle("‹post›", at=(‹15›, ‹30›), diameter=‹8›)', say("A solid round one, µm.", "단단한 둥근 것, µm."), name=say("a name in quotation marks", "따옴표로 이름"), at=say("(x, y) of its middle", "가운데 (x, y)"), diameter="µm", z=say("(from, to)", "(어디부터, 어디까지)")),
        "polygon": Help('polygon("‹wing›", [(‹20›, ‹30›), (‹50›, ‹32›), (‹50›, ‹29›)])', say("A solid one of three corners or more, µm.", "꼭짓점 셋 이상의 단단한 다각형, µm."), name=say("a name in quotation marks", "따옴표로 이름"), points="[(x, y), ..]", round=say("the radius of its corners, µm", "모서리의 반지름, µm")),
        "cylinder": Help('cylinder("‹post›", at=(‹15›, ‹30›), diameter=‹8›)', say("A solid post; size needs z.", "단단한 기둥. size 에 z 가 있어야 합니다."), at=say("(x, z) of its middle", "가운데 (x, z)"), diameter="µm", y=say("(from, to)", "(어디부터, 어디까지)")),
        "drawing": Help('drawing("‹mark›", file="‹wing.svg›", x=(‹20›, ‹60›), y=‹40›)', say("The shape of a picture or an SVG, solid.", "그림이나 SVG 의 형상을 단단한 것으로."), file=say("a PNG or an SVG beside the script", "스크립트 옆의 PNG 나 SVG"), x=say("(from, to)", "(어디부터, 어디까지)"), y=say("where its lowest is", "아래 끝의 자리")),
        "fluid": Help("fluid(‹air›)", say("Which gas.", "어떤 기체인지."), gas=", ".join(GASES), temperature="K", pressure=say("atmospheres", "기압")),
        "wind": Help("wind(‹200›)", say("What comes in, m/s.", "들어오는 바람, m/s."), speed=say("m/s, or (along x, along y)", "m/s, 또는 (x 쪽, y 쪽)")),
        "edge": Help('edge("‹right›", "‹open›")', say("What is at a side of the box: a wall, or the air outside.", "상자의 한 변: 벽(거울), 또는 바깥의 공기(완화)."), side='"left", "right", "bottom", "top", "front", "back", "all"', kind=say('"wall" throws the gas back; "open" draws it to what is outside; "around" goes on at the other side', '"wall" 은 되돌리고, "open" 은 바깥의 값으로 끌어당기고, "around" 는 반대쪽으로 이어집니다'), temperature=say("K; of the wall, or outside", "K. 벽의, 또는 바깥의 온도"), pressure=say("atmospheres, outside", "바깥의 기압"), speed=say("m/s, outside; the wind, if there is one", "바깥의 바람, m/s. 안 적으면 wind 를 따릅니다")),
        "temperature": Help('temperature("‹wire›", ‹600›)', say("How warm a solid is held.", "물체를 붙들어 두는 온도."), name=say("which", "무엇을"), kelvin="K"),
        "heater": Help('heater("‹spot›", ‹600›, x=(‹10›, ‹14›), y=(‹28›, ‹32›))', say("A warm place that the fluid passes.", "유체가 지나가는 데우는 자리."), name=say("a name in quotation marks", "따옴표로 이름"), kelvin="K", x=say("(from, to)", "(어디부터, 어디까지)"), y=say("(from, to)", "(어디부터, 어디까지)"), at="(x, y)", diameter="µm"),
        "move": Help('move("‹post›", velocity=(‹50›, ‹0›))', say("Goes on moving, from the beginning.", "처음부터 계속 움직입니다."), name=say("which", "무엇을"), velocity="m/s, (x, y)"),
        "turn": Help('turn("‹blade›", ‹3.5›)', say("Goes on turning, from the beginning.", "처음부터 계속 돕니다."), name=say("which", "무엇을"), turns=say("turns in a µs, against the clock", "µs 에 몇 바퀴, 반시계 방향")),
        "grains": Help("grains(‹120›, ‹silica›, diameter=‹1.2›)", say("Balls that the fluid carries; with a length, rods.", "유체가 나르는 공. length 를 주면 막대."), how_many=say('how many, or "2%" of the room', '개수, 또는 채운 비율 "2%"'), material=say("what they are of, or kg/m³", "재료, 또는 kg/m³"), diameter="µm", length=say("µm, of a rod", "µm, 막대일 때"), density="kg/m³"),
        "begin": Help('begin("‹still›")', say("How it moves at the beginning.", "처음의 속도."), start=say('"still", "layers", "random", "taylor-green", or a function of x, y in m/s', '"still", "layers", "random", "taylor-green", 또는 x, y 의 함수 (m/s)')),
        "mesh": Help("mesh(‹0.5›)", say("How wide a cell is where all have the same room.", "모두 같은 자리를 차지할 때 셀 하나의 폭."), step="µm"),
        "run": Help("run(until=‹500›)", say("When it ends.", "언제 끝낼지."), until="ns"),
        "model": Help('model("‹field›", order=‹2›)', say("The equation.", "방정식."), equation=say('"field", or "newton" for Navier-Stokes', '"field", 또는 나비에-스토크스 "newton"'), order="2, 3, 4", compressible=say("whether the density moves", "밀도가 움직이는지"), inner=say("directions of heat within a molecule", "분자 안의 열 방향 수"), bath=say("heat is held from outside", "열을 밖에서 붙들지"), by=say('"cells": Gaussian cells that go with the gas; "grid": to check them by', '"cells": 기체와 함께 가는 가우시안 셀. "grid": 검산용 격자')),
        "action": Help('action("‹flap›", key="‹f›", turn=‹-30›, about=(‹53.5›, ‹49.5›), over=‹80›)', say("Moves a part at a key, and back at the next press.", "키를 누르면 부품이 움직이고, 다시 누르면 돌아옵니다."), name=say("what its button is called; the part too, where none is said", "단추에 적힐 이름. part 를 안 적으면 움직일 영역의 이름"),
                       part=say("a region, or [several]", "움직일 영역, 또는 [여럿]"), key=say("one letter", "글자 하나"), turn=say("degrees, against the clock; or a function of ns", "도, 반시계 방향. ns 의 함수도 됩니다"), move=say("(dx, dy) in µm; or a function of ns", "(dx, dy) µm. ns 의 함수도 됩니다"), over=say("ns that it takes", "걸리는 시간, ns"),
                       about=say("(x, y) of the hinge, µm; left out: its middle", "경첩의 (x, y), µm. 빼면 가운데"), at=say("ns, when it begins by itself", "저절로 시작하는 때, ns")),
    }

    @classmethod
    def tell(cls, name):
        if name in GASES:
            _g = GASES[name]
            return f"{_g.name}, {say('viscosity', '동점성')} {_g.viscosity * 1e6:.3g} mm²/s, 300 K"
        return f"{DENSITY[name]:g} kg/m³" if name in DENSITY else ""

    def __init__(self, *_, **__):
        self.at_kelvin, self.atmospheres = 300.0, 1.0
        self.gas, self.winds, self.warm, self.heaters, self.moving, self.turning, self.sown = "air", [], {}, [], {}, {}, []
        self.start, self.step, self.until, self.how = None, None, None, {}
        self.edges, self.asked = {}, set()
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

    def edge(self, side, kind="open", temperature=None, pressure=None, speed=None):
        if side not in (*EDGES, "all") or kind not in ("wall", "open", "around"):
            raise DeckError(say('as in: edge("right", "open") or edge("top", "wall", temperature=350); the sides are ', '이렇게 씁니다: edge("right", "open") 또는 edge("top", "wall", temperature=350). 변의 이름: ') + ", ".join((*EDGES, "all")))
        if kind != "open" and (pressure is not None or speed is not None) or kind == "around" and temperature is not None:
            raise DeckError(say("a pressure and a speed are of what is outside: edge(.., \"open\", pressure=1)", "압력과 바람은 바깥의 값입니다: edge(.., \"open\", pressure=1)"))
        if pressure is not None and not pressure > 0:
            raise DeckError(say("a pressure is above 0", "압력은 0보다 커야 합니다"))
        _v = None if speed is None else tuple(map(float, speed)) if isinstance(speed, (tuple, list)) else (float(speed),)
        self.asked.add(side)
        for _side in EDGES if side == "all" else (side,):
            self.edges[_side] = (kind, None if temperature is None else self._kelvin(temperature), pressure, _v)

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

    def model(self, equation="field", order=2, compressible=True, inner=None, bath=False, power=0.0, seed=1, by="cells"):
        if by not in ("cells", "grid"):
            raise DeckError(say('by is "cells" (Gaussian cells) or "grid"', 'by 는 "cells"(가우시안 셀) 또는 "grid"(격자) 입니다'))
        if equation not in ("field", "newton") or order not in (2, 3, 4) or (inner is not None and inner not in range(6)):
            raise DeckError(say('as in: model("field", order=3); "newton" is Navier-Stokes, order is 2, 3 or 4, inner 0 .. 5', '이렇게 씁니다: model("field", order=3). "newton" 은 나비에-스토크스, order 는 2, 3, 4, inner 는 0 .. 5'))
        self.how = {"equation": equation, "order": order, "gas": bool(compressible), **({} if inner is None else {"inner": inner}), "bath": bool(bath), "power": float(power), "seed": int(seed), "by": by}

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
        _usual, _most = (128, 512) if "z" not in _long else (48 if self.how.get("by", "cells") == "cells" else 64, 128)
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
        _edges = dict(self.edges)
        for _side, _what in self.edges.items():                     # a box that is open on one side does not go on at the other
            _other = next(_o for _o, (_a, _l) in EDGES.items() if _a == EDGES[_side][0] and _o != _side)
            if _what[0] == "open" and self.edges.get(_other, ("around",))[0] == "around":
                _edges[_other] = _what
        for _side, (_kind, _kelvin, _pressure, _speed) in _edges.items():
            _a, _low = EDGES[_side]
            if "xyz"[_a] not in self.sizes:
                if _side in self.asked:
                    raise DeckError(say(f"there is no {_side} without z in size(..)", f"size(..) 에 z 가 없으면 {_side} 도 없습니다"))
                continue
            _from, _to = self.sizes["xyz"[_a]]
            if _kind == "wall":
                _s.items.append(Item("wall", "edge", len(_s.items), {"at": [math.pi] * 3, **({} if _kelvin is None else {"heat": HEAT * _kelvin / self.at_kelvin})}))
                _wide = 3 * self.side / self.flow.grid
                _s.bodies[_s.items[-1].line] = types.SimpleNamespace(depth=lambda *p, _a=_a, _at=_from + _wide if _low else _to - _wide, _w=1 if _low else -1: _w * (_at - p[_a])), [_c + self.side / 2 for _c in _s._corner]
            elif _kind == "open":
                _warm = (_kelvin or self.at_kelvin) / self.at_kelvin
                _s.items.append(Item("open", line=len(_s.items), lead=_v(_speed) if _speed else _v(self.winds[0]) if self.winds else (0.0,),
                                     given={"axis": _a, "low": _low, "end": (_to - _from) / self.side, "warm": _warm, "dense": (_pressure or self.atmospheres) / self.atmospheres / _warm}))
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
    cells: bool = param(False, group="result", label=say("The cells", "셀 보기"), help="A ring for each Gaussian cell: half as far as its variance goes")
    graph: str = param("energy", choices=("energy", "information", "grains", "sweep"), names=[say("energy", "에너지"), say("information", "정보량"), say("rods in line", "막대의 정렬"), say("against the sweep of the script", "sweep 에 따른 값")], group="result", label=say("Curve", "아래 곡선"), help="What is drawn against time")


@dataclasses.dataclass
class Shown(Story):
    deck: FlowDeck
    force: object = None                        # N for each m of depth (N in three dimensions), the mean of the second half; of a sweep


def rings(fluid, sides=8):
    """[n][5]: a ring round the middle of each cell, as it lies: half as far as its variance goes; in three dimensions of those near the plane that is shown."""
    _x, _s = fluid.where()
    if len(_x) == 3:
        _near = np.abs(_x[2] - SIDE / 2) < 0.5 * np.sqrt(_s[2, 2])
        _x, _s = _x[:, _near], _s[:, :, _near]
    _a = np.arange(sides + 1) * 2 * np.pi / sides
    _l = np.sqrt(_s[0, 0])
    _m = _s[0, 1] / _l
    _p = np.stack([_x[0] + 0.5 * _l * np.cos(_a)[:, None], _x[1] + 0.5 * (_m * np.cos(_a)[:, None] + np.sqrt(np.maximum(_s[1, 1] - _m**2, 0)) * np.sin(_a)[:, None])], -1)
    _p = np.concatenate([_p[:-1], _p[1:]], -1).reshape(-1, 4)
    return np.concatenate([_p, np.full((len(_p), 1), 0.45)], -1)


class Probe:
    """What a script measures with, at the end of a run: s.speed(x, y) m/s, s.density(x, y) against that of rest, s.temperature(x, y) K, s.drag and s.lift N/m."""

    def __init__(self, state):
        self.state, self.deck = state, state.deck
        self.drag, self.lift = (math.nan, math.nan) if state.force is None else state.force[:2]

    def _at(self, values, x, y):
        _d, _n = self.deck, self.deck.flow.grid
        _at = tuple(int((_v - _d.sizes[_a][0]) / _d.side * _n) % _n for _a, _v in (("x", x), ("y", y)))
        _v = values[_at]
        return float(_v if not _v.ndim else _v[_v.shape[0] // 2])

    def speed(self, x, y):
        return self._at(np.sqrt((self.state.fluid.fields()[0] ** 2).sum(0)), x, y) * self.deck.units.velocity

    def density(self, x, y):
        return self._at(self.state.fluid.density(), x, y)

    def temperature(self, x, y):
        _t = self.state.fluid.fields()[2]
        if _t is None:
            raise DeckError(say('"newton" has no heat of its own', '"newton" 에는 열이 따로 없습니다'))
        return self._at(np.einsum("ii...->...", _t) / len(_t), x, y) * self.deck.units.warmth


class FlowProgram(Simulator):
    MEASURES = {"force": say("drag and lift on what stands there, the mean of the second half of the run", "놓인 것이 받는 항력과 양력, 뒤 절반의 평균"), "fastest": say("the fastest place", "가장 빠른 곳"), "energy": say("motion, and the heat that is more than at first", "운동과 늘어난 열")}
    NAME, TITLE = "flowfield", say("A fluid of motion and heat", "운동과 열의 유체")
    DESCRIPTION = "A fluid written as a deck (size, region, wind): its mean velocity and its heat tensor, which trade with each other."
    X_LABEL, Y_LABEL = Flowfield.X_LABEL, Flowfield.Y_LABEL
    EXAMPLES, VIEWS, TOOLS, GROUPS, FIRST, SCRIPT, PANEL = EXAMPLES, VIEWS, TOOLS, GROUPS, "ball", ".py", 520
    Settings, Scene = Settings, FlowDeck
    LOOKS = Simulator.LOOKS | {"graph", "names", "cells"}
    SIZE = 1480, 960
    ending = 10.0                               # the end where the script gives none, in times of the equation

    def __init__(self):
        self.old = Flowfield()

    def window(self, settings):
        self.ending = 200.0                      # someone looks on
        return super().window(settings)

    def _of(self, state, settings):
        return dataclasses.replace(state.deck.flow, show=settings.show, graph=settings.graph)

    def play(self, settings, scene, before):
        if not scene.sizes:
            raise DeckError(say("nothing is written yet: size(x=.., y=..), region(..), wind(..)", "아직 적힌 것이 없습니다: size(x=.., y=..), region(..), wind(..)"))
        _until = scene.until * 1e-9 / scene.units.time if scene.until else self.ending
        if before is None or before.deck.text != scene.text or before.deck.sweeps != scene.sweeps:        # another script is another run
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

    # ── what a sweep draws ──

    def settled(self, settings, scene, cancelled):
        _end = scene.until * 1e-9 / scene.units.time if scene.until else type(self).ending
        _fluid = Fluid(scene.flow, scene=scene.scene)
        _state = Shown(_fluid, [_fluid.measure()], scene)
        for _until in (_end / 2, _end):
            _from = _fluid.time
            if scene.flow.gas:
                _fluid.push()                   # what was given before does not count
            while _fluid.time < _until - 1e-9 and not cancelled():
                _fluid.advance(min(_until, _fluid.time + model.PART))
        _state.rows.append(_fluid.measure())
        if scene.flow.gas and not cancelled():
            _state.force = _fluid.push() / (_fluid.time - _from) * scene.units.pressure * scene.units.length ** (len(scene.sizes) - 1)
        return _state

    def usual(self, scene):
        return ("force",) if scene.flow.gas and scene.regions else ("fastest",)

    def measures(self, state, settings, names):
        _u, _all = state.deck.units, {}
        if state.force is not None:
            _all["force"] = Measure(say("Force", "힘"), "N/m" if len(state.deck.sizes) == 2 else "N", {say("drag (along x)", "항력 (x)"): state.force[0], say("lift (along y)", "양력 (y)"): state.force[1]}, True)
        if "fastest" in names:
            _all["fastest"] = Measure(say("Fastest place", "가장 빠른 곳"), "m/s", {say("fastest", "가장 빠른 곳"): float(np.sqrt((state.fluid.fields()[0] ** 2).sum(0)).max()) * _u.velocity})
        if "energy" in names:
            _all["energy"] = Measure(say("Energy", "에너지"), "kJ/m³", {_n: _y[-1] * _u.pressure / 1000 for _, _y, _n in model.curves(state.rows, "energy")})
        return {_k: _m for _k, _m in _all.items() if _k in names}

    def probe(self, state):
        return Probe(state)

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
        _lines = [_l for _l in (self.old.outlines(state, settings), rings(state.fluid) if settings.cells and state.fluid.cells else None) if _l is not None]
        return self._um(np.concatenate(_lines), state.deck) if _lines else None

    def labels(self, state, settings):
        if state is None or not settings.names:
            return []
        _d, _all = state.deck, []
        for _r, _t in ((_r, _d.warm.get(_r.name)) for _r in _d.regions):
            if _r.name not in _d.moving:
                _angles = [_m.said(state.time) for _m in _d.scene._of(_r)]
                _all.append((*_d.scene.now(_r, state.time), "  ".join([_r.name, *([f"{_t:g} K"] if _t else []), *_angles])))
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
        _wide = f"{_d.side / _d.flow.grid:.3g} µm"
        _of = say(f"{state.fluid.where()[0].shape[1]} Gaussian cells of {_wide}", f"가우시안 셀 {state.fluid.where()[0].shape[1]}개, 폭 {_wide}") if state.fluid.cells else say(f"{_d.flow.grid} places of {_wide} along a side", f"한 변에 {_d.flow.grid}칸, 한 칸 {_wide}")
        _line = say(f"{said(state.time * _u.time, 's')}. {_u.gas.name} {_d.at_kelvin:g} K, {_of}. Fastest {_fast:.3g} m/s.",
                    f"{said(state.time * _u.time, 's')}. {_u.gas.name} {_d.at_kelvin:g} K, {_of}. 가장 빠른 곳 {_fast:.3g} m/s.")
        _broken = state.rows[-1]["broken"]
        return _line + (say(f" Theta is no variance at {100 * _broken:.2g} % of the places", f" Θ 가 분산이 아닌 자리 {100 * _broken:.2g} %") if _broken else "")

    # ── what moves at a key ──

    def push(self, state, scene, name):
        if state is not None and state.deck.scene.motions.get(name):
            state.deck.scene.motions[name].push()

    def motion(self, state, name):
        _m = None if state is None else state.deck.scene.motions.get(name)
        return None if _m is None else (_m, state.time)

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
