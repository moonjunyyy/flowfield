"""Scenes: how the lines are read, what the shapes of files are, and what they do to the fluid."""
import math
import os
import struct

import numpy as np
import pytest
from m00nny_utils.util.png import save_png

from m00nny_utils.simulator import files
from m00nny_utils.simulator.scene import SceneError

from flowfield import model
from flowfield.fluid import Fluid, Settings
from flowfield.scene import SIDE, Scene

SCENES = os.path.join(os.path.dirname(__file__), "..", "scenes")


def places(d, n):
    return np.meshgrid(*(np.arange(n) * SIDE / n,) * d, indexing="ij")


def solid(text, d=2, n=64, folder=".", time=0.0):
    return Scene(text, folder).holds(places(d, n), 1.0, time)[3]


def size(share):
    """The area or volume it takes."""
    return share.sum() * (SIDE / share.shape[0]) ** share.ndim


@pytest.mark.parametrize("line,area", [
    ("wall circle at 50% 50% size 2", math.pi), ("wall circle at 0 0 size 2", math.pi), ("wall circle at 3 3 size 3 1", 0.75 * math.pi),
    ("wall box at 3 3 size 2 1 turn 30", 2), ("wall line from 1 1 to 4 5 width 0.4", 2 + 0.04 * math.pi), ("wall polygon points 1,1 4,1 1,3", 3),
    ("wall outside circle at 3 3 size 4", SIDE**2 - 4 * math.pi), ("wall where (x - 3)^2 + (y - 3)^2 < 1", math.pi), ("wall where 2 < y < 3 and x > pi", math.pi),
    ("wall box at 95% 50% size 1 1 turning 1 moving 1 0  # round the edge", 1)])
def test_shapes(line, area):
    assert abs(size(solid(line)) - area) < 0.04 * area
    assert abs(size(solid(line, time=1.3)) - area) < 0.04 * area


@pytest.mark.parametrize("line,volume", [("wall ball at 3 3 3 size 3", 4.5 * math.pi), ("wall circle at 3 3 size 2", math.pi * SIDE), ("wall circle at 3 3 3 size 2 2 1", math.pi),
                                         ("wall box at 3 3 3 size 2 2 1", 4)])
def test_bodies(line, volume):
    assert abs(size(solid(line, 3, 48)) - volume) < 0.08 * volume


@pytest.mark.parametrize("line", [
    "wal circle", "wall", "wall circle at 1 1", "wall circle size 1", "wall circle at a b size 1", "wall circle at 1 1 size -1", "wall circle at 1 1 size 1 colour 2", "wall circle at size 1",
    'wall picture "nowhere.png" at 1 1 size 1', "wall polygon points 1,1 2,2", "wall where import os", "wall where __import__('os').system('ls') < 1", "wall where x.real < 1", "wall where [1][0] < 1",
    "u = x +", "u = foo(x)", "wind", "wind 0 0", "flow circle at 1 1 size 1", "heat -1 circle at 1 1 size 1", "start here", "tau much", 'wall picture "open at 1 1 size 1'])
def test_what_cannot_be_read_is_said_with_its_line(line):
    with pytest.raises(SceneError, match="2"):
        Scene("wind 1 0\n" + line, known={"tau": float})


def test_settings_in_a_scene():
    _s, _scene = model.scene_of(model.ProgramSettings(scene="tau 0.3\norder 3\nheat 0.5\nheat 2 circle at 1 1 size 1\n"))
    assert (_s.order, len(_scene.items)) == (3, 1) and abs(_s.tau - 0.3) < 1e-9 and abs(_s.heat - 0.5) < 1e-9
    with pytest.raises(ValueError):
        model.scene_of(model.ProgramSettings(scene="tau 1000\n"))


@pytest.mark.parametrize("name", [_n for _n in model.EXAMPLES if _n != "own"])
def test_examples(name):
    _s, _scene = model.scene_of(model.ProgramSettings(example=name, grid=64))
    _f = Fluid(_s, scene=_scene, threads=1)
    _f.advance(0.2)
    _m = _f.measure()
    assert np.isfinite(_m["motion"]) and _m["motion"] > 1e-4 and _m["broken"] == 0          # Theta is a variance everywhere


@pytest.mark.parametrize("name", sorted(_n for _n in os.listdir(SCENES) if _n.endswith(".txt")))
def test_scenes_of_the_folder(name):
    _s, _scene = model.scene_of(model.ProgramSettings(scene=os.path.join(SCENES, name)))
    _s.grid = 64 if _s.dimensions == 2 else 24
    _f = Fluid(_s, scene=_scene, threads=2)
    assert _f.solid.max() > 0.5
    _f.advance(0.05)
    assert np.isfinite(_f.measure()["motion"])


def test_a_picture(tmp_path):
    """Dark is wall; its upper side is up."""
    _p = np.full((40, 80, 3), 255, np.uint8)
    _p[:20, :20] = 0
    save_png(tmp_path / "a.png", _p)
    _s = solid('wall picture "a.png" at 50% 50% size 4', folder=tmp_path)
    assert abs(size(_s) - 1) < 0.05
    assert _s[tuple(int(_c / SIDE * 64) for _c in (SIDE / 2 - 1.5, SIDE / 2 + 0.5))] == 1
    assert model.Flowfield().line_for("b/a.png").startswith("wall picture") and model.Flowfield().line_for("a.txt") is None


@pytest.mark.parametrize("way", range(5))
def test_png_of_every_filter(tmp_path, way):
    import zlib
    _p = np.random.default_rng(0).integers(0, 256, (7, 9, 4)).astype(int)
    _raw = b""
    for _y in range(7):
        _row = bytearray([way])
        for _x in range(9):
            for _c in range(4):
                _l, _u, _k = _p[_y, _x - 1, _c] if _x else 0, _p[_y - 1, _x, _c] if _y else 0, _p[_y - 1, _x - 1, _c] if _x and _y else 0
                _guess = [0, _l, _u, (_l + _u) // 2, min((_l, _u, _k), key=lambda _v: abs(_l + _u - _k - _v))][way]     # noqa: B023
                _row.append(int(_p[_y, _x, _c] - _guess) & 255)
        _raw += bytes(_row)
    _part = lambda _k, _d: struct.pack(">I", len(_d)) + _k + _d + struct.pack(">I", zlib.crc32(_k + _d))        # noqa: E731
    (tmp_path / "f.png").write_bytes(b"\x89PNG\r\n\x1a\n" + _part(b"IHDR", struct.pack(">IIBBBBB", 9, 7, 8, 6, 0, 0, 0)) + _part(b"IDAT", zlib.compress(_raw)) + _part(b"IEND", b""))
    assert (files.png(tmp_path / "f.png") == _p).all()


@pytest.mark.parametrize("inside,wide,share", [
    ('<circle cx="5" cy="5" r="4"/>', 1, math.pi / 4), ('<path d="M1,5 A4,4 0 0 1 9,5 A4,4 0 1 1 1,5 Z"/>', 1, math.pi / 4), ('<path d="M1 5a4 4 0 018 0a4 4 0 01-8 0z"/>', 1, math.pi / 4),
    ('<g transform="translate(3 2) rotate(90)"><rect width="4" height="2"/></g>', 0.5, 1), ('<polygon points="0,0 4,0 0,4"/>', 1, 0.5),
    ('<path fill-rule="evenodd" d="M0,0H8V8H0Z M2,2h4v4h-4z"/>', 1, 0.75), ('<path d="M0,0 Q4,0 4,4 T8,8 L0,8 Z"/>', 1, 0.5),
    ('<line x1="0" y1="0" x2="10" y2="0" style="stroke:#000;stroke-width:2"/>', 6, (20 + math.pi) / 24), ('<rect width="4" height="4" fill="none"/><rect x="9" width="4" height="4"/>', 1, 1)])
def test_svg(tmp_path, inside, wide, share):
    (tmp_path / "a.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg">{inside}</svg>')
    _marks, _wide = files.marks(str(tmp_path / "a.svg"))
    assert abs(_wide - wide) < 0.01 * wide and abs(_marks.mean() - share) < 0.01


def cube(low, high):
    _c = np.array([[low if not _i >> _k & 1 else high for _k in range(3)] for _i in range(8)], float)
    return _c, [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]


def test_a_body_of_triangles(tmp_path):
    """A box 1 x 2 x 4 with z upward, in the three ways it is written; its height becomes y."""
    _c, _f = cube(0, 1)
    _c = _c * [1, 2, 4] + 7
    _t = np.array([[_c[_q[0]], _c[_q[_k]], _c[_q[_k + 1]]] for _q in _f for _k in (1, 2)])
    (tmp_path / "a.stl").write_bytes(b"\0" * 80 + struct.pack("<I", 12) + b"".join(struct.pack("<12fH", 0, 0, 0, *_x.ravel(), 0) for _x in _t))
    (tmp_path / "b.stl").write_text("solid b\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join("vertex {} {} {}\n".format(*_v) for _v in _x) + "endloop\nendfacet\n" for _x in _t) + "endsolid\n")
    (tmp_path / "c.obj").write_text("".join("v {} {} {}\n".format(*_v) for _v in _c) + "".join("f " + " ".join(f"{_i + 1}//1" for _i in _q) + "\n" for _q in _f))
    for _name in ("a.stl", "b.stl", "c.obj"):
        _in, _sides = files.body(str(tmp_path / _name), 64)
        assert _in.all() and np.allclose(_sides, [1, 4, 2])
        _s = solid(f'wall model "{_name}" at 50% 50% 50% size 1', 3, 48, tmp_path)
        assert abs(size(_s) - 8) < 0.4
    assert abs(size(solid('wall model "a.stl" at 50% 50% size 1', 2, 64, tmp_path)) - 4) < 0.2      # cut through its middle


def test_a_round_body_with_a_hole_in_its_surface(tmp_path):
    _a, _b = np.meshgrid(np.linspace(0, math.pi, 25), np.linspace(0, 2 * math.pi, 49), indexing="ij")
    _p = np.stack([np.sin(_a) * np.cos(_b), np.sin(_a) * np.sin(_b), np.cos(_a)], -1)
    _t = np.concatenate([np.stack([_p[:-1, :-1], _p[1:, :-1], _p[1:, 1:]], -2).reshape(-1, 3, 3), np.stack([_p[:-1, :-1], _p[1:, 1:], _p[:-1, 1:]], -2).reshape(-1, 3, 3)])
    _t = np.delete(_t, 500, 0)
    (tmp_path / "a.stl").write_bytes(b"\0" * 80 + struct.pack("<I", len(_t)) + b"".join(struct.pack("<12fH", 0, 0, 0, *_x.ravel(), 0) for _x in _t))
    assert abs(files.body(str(tmp_path / "a.stl"), 64)[0].mean() - math.pi / 6) < 0.01


def test_a_drawing(tmp_path):
    """An L seen from the front, whose step is nearer the viewer on the left: the three views in their places on a sheet, as
    outlines and filled, and as a file each."""
    _box = lambda _x, _y, _w, _h: f'<rect x="{_x}" y="{_y}" width="{_w}" height="{_h}"/>'        # noqa: E731
    _front, _side, _top = '<path d="M0,0h40v20h40v40h-80z"/>', _box(0, 0, 30, 60), '<path d="M0,0h80v30h-40v-15h-40z"/>'
    _put = lambda _s, _x, _y: f'<g transform="translate({_x} {_y})">{_s}</g>'       # noqa: E731
    _svg = lambda _inside, _style: f'<svg xmlns="http://www.w3.org/2000/svg" {_style}>{_inside}</svg>'      # noqa: E731
    _all = []
    for _i, _style in enumerate(('fill="black"', 'fill="none" stroke="black" stroke-width="0.5"')):
        (tmp_path / f"s{_i}.svg").write_text(_svg(_put(_front, 10, 60) + _put(_side, 120, 60) + _put(_top, 10, 10), _style))
        _all.append(files.views({"sheet": str(tmp_path / f"s{_i}.svg")}, 80))
    for _n, _v in (("front", _front), ("side", _side), ("top", _top)):
        (tmp_path / f"{_n}.svg").write_text(_svg(_v, 'fill="black"'))
    _all.append(files.views({_n: str(tmp_path / f"{_n}.svg") for _n in ("front", "side", "top")}, 80))
    for _in, _sides in _all:
        assert np.allclose(_sides, [1, 0.75, 0.375], atol=0.01)
        _x, _y, _z = (np.array(_in.shape) * [0.25, 0.5, 0.25]).astype(int)
        assert _in[_x, _y, _z] and not _in[_x, _y, -_z]             # left: the top view has it behind only
        assert _in[-_x, _y // 2, -_z] and not _in[-_x, -_y // 3, _z]        # right: low, and in front as well
        assert abs(_in.mean() - (0.5 * 0.5 + 0.5 * 2 / 3)) < 0.03
    with pytest.raises(ValueError):
        files.views({"front": str(tmp_path / "front.svg")}, 40)


def test_the_wind_goes_round_a_ball():
    _s, _scene = model.scene_of(model.ProgramSettings(scene="wind 1 0\nwall circle at 40% 50% size 1.2\nheat 4\ntau 0.0025\n", grid=48))
    _f = Fluid(_s, scene=_scene, threads=2)
    _f.advance(2.0)
    _u = _f.fields()[0]
    _x = int(0.4 * 48)
    assert np.hypot(*_u)[_x, 24] < 0.03                             # it stands
    assert _u[0][_x].max() > 1.1                                   # faster beside it
    assert _u[0][int(0.62 * 48), 24] < 0.5                          # slow behind it
    assert abs(_u[0][1:4].mean() - 1) < 0.05                        # and blown in as it was given


def test_what_turns_takes_the_fluid_with_it():
    _s, _scene = model.scene_of(model.ProgramSettings(scene="start still\nwall circle at 50% 50% size 2 turning 1\nheat 0.2\ntau 0.05\n", grid=48))
    _f = Fluid(_s, scene=_scene, threads=2)
    _f.advance(1.0)
    _u, _x = _f.fields()[0], np.array(places(2, 48)) - SIDE / 2
    _r = np.hypot(*_x)
    assert np.abs((_u - np.stack([-_x[1], _x[0]]))[:, _r < 0.7]).max() < 0.03
    assert ((_u[1] * _x[0] - _u[0] * _x[1]) / np.maximum(_r, 0.1)**2)[(_r > 1.1) & (_r < 1.3)].min() > 0.05
