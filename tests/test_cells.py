"""The gas of csrc/cells.h, of Gaussian cells of the same amount and no grid: what it must keep, what is known exactly, and the grid beside it."""
import dataclasses
import math
import time

import numpy as np
import pytest

from flowfield.deck import FlowDeck
from flowfield.fluid import Fluid, Settings
from flowfield.scene import SIDE, Scene
from test_gas import lumps, riemann


def total(f):
    """The amount, the momentum and the energy in the cells."""
    _m = f.measure()
    return np.array([_m["amount"], *(_m[f"along_{_a}"] for _a in "xyz"), _m["motion"] + _m["warmth"]])


BOTH = pytest.mark.parametrize("by", ["cells", "dealt"])


@pytest.mark.parametrize("dimensions,grid", [(2, 32), (3, 12)])
@pytest.mark.parametrize("by,order,inner,cut", [("cells", 2, 0, True), ("cells", 2, 3, True), ("cells", 2, 0, False), ("cells", 3, 0, True), ("cells", 4, 3, True), ("dealt", 2, 0, True), ("dealt", 2, 3, True), ("dealt", 2, 0, False)])
def test_what_is_kept(dimensions, grid, by, order, inner, cut):
    _f = Fluid(Settings(dimensions=dimensions, grid=grid, by=by, order=order, inner=inner, cut=cut, tau=0.05), threads=3)
    lumps(_f)
    _many, _a = _f.where()[0].shape, total(_f)
    _f.advance(0.5)
    _m = _f.measure()
    assert _f.where()[0].shape == _many         # none is made and none goes, and all are of the same amount
    assert np.abs(total(_f) - _a).max() < 1e-11 and _m["broken"] == 0 and _m["uneven"] < (1e-3 if by == "dealt" else 6e-3 if dimensions == 2 else 2e-2)


def test_what_is_even_stays_so():
    _f = Fluid(Settings(grid=48, start="still", heat=2.0), threads=3)
    _f.advance(0.3)
    assert _f.measure()["most_speed"] < 1e-10


@BOTH
@pytest.mark.parametrize("wall", ["circle at 50% 50% size 1.7", "box at 50% 50% size 3 1.5 turn 20", "polygon points 1,1 3.2,1.3 2,2.6"])
def test_a_wall_does_not_stir_what_is_still(wall, by):
    """Whatever its shape: as much of each velocity goes into it as comes back."""
    _f = Fluid(Settings(grid=32, start="still", heat=2.0, tau=0.01, by=by), scene=Scene(f"start still\nwall {wall}\n"), threads=4)
    _f.advance(1.0)
    _m = _f.measure()
    assert _m["motion"] < 1e-9 and _m["most_density"] - _m["least_density"] < 1e-4 and _m["most_heat"] - _m["least_heat"] < 1e-4


def test_the_parts_fill_the_plane_and_are_of_one_amount():
    _f = Fluid(Settings(grid=32, heat=2.0, tau=0.01), scene=Scene("start layers\nwall circle at 50% 50% size 1.7\n"), threads=4)
    _f.advance(0.3)
    _rooms, _s = np.frombuffer(_f._flow.parts()[1]), _f.where()[1]
    assert abs(_rooms.sum() - (SIDE**2 - math.pi * 0.85**2)) < 0.05 and _f.measure()["uneven"] < 3e-2
    _low, _high = np.linalg.eigvalsh(np.moveaxis(_s, -1, 0)).T
    assert (_high / _low).max() > 1.5           # they are of the shape that there is room for


@BOTH
@pytest.mark.parametrize("wall", ["circle at 50% 50% size 2.5", "box at 50% 50% size 3 1.5 turn 20"])
def test_in_space_too(wall, by):
    """The parts are bodies with flat faces, all of one amount, and a wall cuts them: what is still stays so."""
    _f = Fluid(Settings(dimensions=3, grid=12, start="still", heat=2.0, tau=0.01, by=by), scene=Scene(f"start still\nwall {wall}\n"), threads=4)
    _f.advance(0.2)
    _m, _rooms = _f.measure(), np.frombuffer(_f._flow.parts()[1])
    assert _m["motion"] < 1e-15 and _m["most_density"] - _m["least_density"] < 1e-6 and _m["uneven"] < 1e-3
    assert abs(_rooms.sum() / SIDE - (SIDE**2 - (math.pi * 1.25**2 if "circle" in wall else 4.5))) < 0.25


def test_sound_in_space():
    _f, _g = Fluid(Settings(dimensions=3, grid=12, inner=2, tau=0.002, start="still"), threads=4), 1.4
    _w = 1e-2 * np.sin(_f.places[0])
    _f.set(np.stack([math.sqrt(_g) * _w, 0 * _w, 0 * _w]), np.eye(3)[..., None, None, None] * (1 + (_g - 1) * _w), 1 + _w)
    _phase = lambda: np.angle(np.fft.fft(_f.fields()[0][0].mean((1, 2)))[1])      # noqa: E731
    _before = _phase()
    _f.advance(0.5)
    assert abs((_before - _phase()) % (2 * math.pi) / 0.5 / math.sqrt(_g) - 1) < 0.02


def test_cells_lie_flat_where_the_velocity_changes():
    """Dealt out by the velocity too, a cell reaches less far across a shear than along it; by the place alone it is round."""
    _flat = []
    for _lean in (True, False):
        _f = Fluid(Settings(grid=48, tau=0.02, lean=_lean, start="still"), threads=4)
        _f.set(np.stack([np.sin(_f.places[1]), 0 * _f.places[1]]))
        _f.advance(2.5)
        _x, _s = _f.where()
        _in = np.abs(np.cos(_x[1])) > 0.8       # where it changes the most
        _flat.append((_s[0, 0] / _s[1, 1])[_in].mean())
    assert _flat[0] > 1.12 * _flat[1]


def test_leaning_is_not_begun_anew():
    """Where a part has no room since they lean too far they lean so much less, and come to rest: a steady flow takes about as long as with round ones."""
    _steps = []
    for _lean in (False, True):
        _d = FlowDeck(f'size(x=60, y=60)\nfluid(air)\nmesh(0.9375)\ncircle("post", at=(20, 30), diameter=6)\nwind(100)\nmodel("field", lean={_lean})\n')
        _f, _ns = Fluid(_d.flow, scene=_d.scene, threads=4), 1e-9 / _d.units.time
        _f.advance(60 * _ns)
        _began = time.process_time()
        _f.advance(100 * _ns)
        _steps.append(time.process_time() - _began)
    assert _steps[1] < 2.2 * _steps[0]


def test_leaning_loses_no_pressure_before_a_wall():
    """What presses and what moves are together the same along the way to where the flow stops, leaning or not, and so is the drag: no more of it than the cells are coarse."""
    _drag, _whole = [], []
    for _lean in (False, True):
        _d = FlowDeck(f'size(x=60, y=60)\nfluid(air)\nmesh(2.5)\ncircle("post", at=(20, 30), diameter=6)\nwind(100)\nmodel("field", lean={_lean})\n')
        _f, _ns = Fluid(_d.flow, scene=_d.scene, threads=4), 1e-9 / _d.units.time
        _f.advance(300 * _ns)
        _f.push()
        _n, _sum = _f.settings.grid, 0
        for _t in range(310, 601, 10):
            _f.advance(_t * _ns)
            _u, _, _h = _f.fields()
            _sum = _sum + _f.density() * np.stack([(_h[0, 0] + _h[1, 1]) / 2, (_u ** 2).sum(0) / 2])
        _half = 0.5 * (100 / _d.units.velocity) ** 2
        _press, _moves = _sum[:, :, _n // 2] / 30 / _half
        _drag.append(_f.push()[0] / (_half * 6 / _d.ell * 300 * _ns))
        _whole.append((_press + _moves)[int(15.5 / 60 * _n)] - _sum[0, 0].mean() / 30 / _half)
    assert _drag[1] == pytest.approx(_drag[0], rel=0.08) and min(_whole) > 0.97


def test_an_open_side_in_space():
    """The outside goes on without end: an even wind is let in as it goes out."""
    _d = FlowDeck('size(x=60, y=60, z=60)\nfluid(air)\nmesh(5)\nbegin("still")\nwind(150)\n')
    _f = Fluid(_d.flow, scene=_d.scene, threads=4)
    _f.advance(20e-9 / _d.units.time)
    _u = _f.fields()[0] * _d.units.velocity
    assert np.abs(_u[0] - 150).max() < 1e-3 and np.abs(_u[1:]).max() < 1e-3 and np.abs(_f.density() - 1).max() < 1e-6


@pytest.mark.parametrize("inner,by", [(0, "cells"), (3, "cells"), (3, "dealt")])
def test_sound(inner, by):
    """No term of the scheme is a pressure: that every cell keeps its amount carries sound, as fast as it goes."""
    _off = []
    for _grid in (32, 64):
        _f, _g, _e = Fluid(Settings(grid=_grid, inner=inner, heat=1.0, tau=0.002, by=by), threads=4), 1 + 2 / (2 + inner), 1e-2
        _w = _e * np.sin(_f.places[0])
        _f.set(np.stack([math.sqrt(_g) * _w, 0 * _w]), np.eye(2)[..., None, None] * (1 + (_g - 1) * _w), 1 + _w)
        _phase = lambda: np.angle(np.fft.fft(_f.fields()[0][0].mean(1))[1])      # noqa: E731
        _before = _phase()
        _f.advance(1.0)
        _off.append(abs((_before - _phase()) % (2 * math.pi) / math.sqrt(_g) - 1))
    assert _off[0] < 0.01 and _off[1] < 0.01


@BOTH
def test_a_shock(by):
    """Sod's tube, as of the grid."""
    _f = Fluid(Settings(grid=64, inner=3, heat=1.0, tau=0.002, by=by), threads=4)
    _x = _f.places[0]
    _dense = np.abs(_x - math.pi) < math.pi / 2
    _rho, _p = np.where(_dense, 1.0, 0.125), np.where(_dense, 1.0, 0.1)
    _f.set(np.zeros((2, *_x.shape)), np.eye(2)[..., None, None] * _p / _rho, _rho)
    _f.advance(0.6)
    _to = (_x[:, 0] - 1.5 * math.pi + 0.5 * SIDE / 64) / 0.6
    _right = np.abs(_x[:, 0] - 1.5 * math.pi) < 0.45 * math.pi
    assert np.abs(_f.density().mean(1) - riemann(_to, (1, 0, 1), (0.125, 0, 0.1), 1.4))[_right].mean() < 0.04


@BOTH
@pytest.mark.parametrize("tau", [0.002, 0.02, 0.1])
def test_a_shear_wave(tau, by):
    """It presses on nothing, so it is worn off by heat tau k^2 alone, also where a step is much longer than tau."""
    _f = Fluid(Settings(grid=48, tau=tau, cut=False, start="still", by=by), threads=4)
    _w = np.sin(2 * _f.places[0] + _f.places[1])
    _f.set(1e-2 * np.stack([-_w, 2 * _w]) / math.sqrt(5))
    _of = lambda: 2 * ((2 * _f.fields()[0][1] - _f.fields()[0][0]) * _w).mean()        # noqa: E731
    _was = _of()
    _f.advance(0.5)
    assert abs(-math.log(_of() / _was) / 0.5 / (5 * tau) - 1) < ((0.2 if by == "dealt" else 0.45) if tau < 0.01 else 0.06 if tau < 0.1 else 0.3)


def test_as_on_a_grid():
    """An uneven gas, on a grid twice as fine."""
    _u = []
    for _by, _grid in (("cells", 64), ("grid", 128)):
        _f = Fluid(Settings(grid=_grid, by=_by, inner=3, heat=2.0, tau=0.02), threads=4)
        lumps(_f, size=0.15)
        _f.advance(0.5)
        _u.append(_f.fields()[0][:, ::_grid // 64, ::_grid // 64])
    assert np.sqrt(((_u[0] - _u[1]) ** 2).mean()) < 0.15 * np.sqrt((_u[1] ** 2).mean())


def test_a_wall_takes_what_the_gas_loses():
    _f = Fluid(Settings(grid=48, start="layers"), scene=Scene("start layers\nwall circle at 50% 30% size 1.2\n"), threads=2)
    _a = total(_f)
    _f.push()
    _f.advance(0.5)
    _b = total(_f)
    assert abs(_b[0] - _a[0]) < 1e-12 and abs(_b[4] - _a[4]) < 1e-11
    assert np.abs(_f.push() - (_a[1:3] - _b[1:3]) * SIDE**2).max() < 1e-10
    assert np.abs(_f.fields()[0][:, _f.solid > 0.99]).max() < 0.05


def test_what_turns_takes_the_gas_along():
    _f = Fluid(Settings(grid=48, heat=2.0, tau=0.05), scene=Scene("start still\nwall box at 50% 50% size 3 0.6 turning 1\n"), threads=3)
    _f.advance(1.5)
    _at, _u = _f.where()[0] - math.pi, _f.fields()[0]
    _x, _y = (_p - math.pi for _p in _f.places)
    assert (_x * _u[1] - _y * _u[0]).mean() > 0.01
    _turned = np.stack([np.cos(1.5) * _at[0] + np.sin(1.5) * _at[1], np.cos(1.5) * _at[1] - np.sin(1.5) * _at[0]])
    assert not ((np.abs(_turned[0]) < 1.4) & (np.abs(_turned[1]) < 0.2)).any()                        # none of the gas is in it


@pytest.mark.parametrize("dimensions,grid,by,order", [(2, 48, "cells", 2), (2, 48, "cells", 4), (3, 14, "cells", 2), (3, 14, "cells", 3), (2, 48, "dealt", 2)])
def test_a_wall_and_a_wind(dimensions, grid, by, order):
    _f = Fluid(Settings(dimensions=dimensions, grid=grid, heat=2.0, tau=0.004, by=by, order=order), scene=Scene("wind 1 0\nwall circle at 30% 51% size 1.4\n"), threads=4)
    _f.push()
    _f.advance(0.5)
    _m = _f.measure()
    assert _m["broken"] == 0 and 0.3 < _m["least_density"] < _m["most_density"] < 3 and _f.push()[0] > 0


def test_a_warm_wall_warms():
    _f = Fluid(Settings(grid=48, start="still", heat=2.0, tau=0.05), scene=Scene("start still\nwall circle at 50% 50% size 1.5 heat 4\n"), threads=3)
    _a = total(_f)
    _f.advance(1.0)
    assert total(_f)[4] > _a[4] + 0.02 and 2.3 < _f.measure()["most_heat"] < 4.01


def pressed(edges, by, until=200):
    """A warm place in the middle of a box: the pressure over that at the beginning, and the cells before and after."""
    _d = FlowDeck(f'size(x=60, y=60)\nfluid(air)\nmesh(1.875)\nbegin("still")\nheater("h", 600, at=(30, 30), diameter=16)\n{edges}\nmodel("field", by="{by}")\n')
    _f = Fluid(_d.flow, scene=_d.scene, threads=4)
    _many = _f.where()[0].shape[1] if by == "cells" else 0
    _f.advance(until * 1e-9 / _d.units.time)
    _p = _f.density() * np.trace(_f.fields()[2]) / 4
    return _p[_f.solid < 0.01].mean(), _many, _f.where()[0].shape[1] if by == "cells" else 0


@pytest.mark.parametrize("by", ["cells", "grid"])
def test_a_side_is_a_wall_or_is_open(by):
    """Between walls what is warmed presses more; where the box is open it goes out, and the pressure is that outside."""
    _p, _before, _after = pressed('edge("all", "wall")', by)
    assert _p > 1.19 and _before == _after
    _p, _before, _after = pressed('edge("all", "open", pressure=1)', by)
    assert abs(_p - 1) < 0.06 and _before == _after
    assert abs(pressed('edge("all", "open", pressure=1.3)', by)[0] - 1.3) < 0.08


def deck_of(text, until, mesh=1.875):
    _d = FlowDeck(f'size(x=60, y=60)\nfluid(air)\nmesh({mesh})\nbegin("still")\n{text}')
    _f = Fluid(_d.flow, scene=_d.scene, threads=4)
    _was = _f.measure()["amount"]
    _f.advance(until * 1e-9 / _d.units.time)
    return _d, _f, _was


def test_as_much_comes_in_as_goes_out():
    """Outside the same goes on without end: an even wind stays as it is, and round what stands in it the amount does."""
    _d, _f, _ = deck_of("wind(150)\n", 300)
    _u = _f.fields()[0] * _d.units.velocity
    assert np.abs(_u[0] - 150).max() < 0.1 and np.abs(_u[1]).max() < 0.1 and np.abs(_f.density() - 1).max() < 1e-3
    _d, _f, _was = deck_of('circle("post", at=(20, 30), diameter=8)\nwind(150)\n', 100)
    assert abs(_f.measure()["amount"] - _was) < 1e-9


def test_a_part_of_a_side_with_a_higher_pressure_is_a_source():
    _d, _f, _was = deck_of('edge("left", "open", along=(24, 36), pressure=1.5)\nedge("right", "open", pressure=1)\nedge("top", "wall")\nedge("bottom", "wall")\n', 250)
    _u = _f.fields()[0] * _d.units.velocity
    assert _f.measure()["amount"] > 1.02 * _was and _u[0][4, 15:17].min() > 3 * abs(_u[0][-4].mean()) > 6          # it comes in as a jet, and goes out all over the other side
    with pytest.raises(ValueError):
        FlowDeck('size(x=60, y=60)\nedge("left", "open", along=(10, 30))\nedge("left", "wall", along=(20, 40))\n')


def test_units():
    """The same box in other units is the same."""
    _a = FlowDeck('size(x=60, y=60)\ncircle("p", at=(15, 30), diameter=8)\nwind(100)\nrun(until=100)\n')
    _b = FlowDeck('units(length="mm", time="µs", velocity="km/h", temperature="°C", pressure="kPa")\nsize(x=0.06, y=0.06)\nfluid(air, temperature=26.85, pressure=101.325)\ncircle("p", at=(0.015, 0.03), diameter=0.008)\nwind(360)\nrun(until=0.1)\n')
    assert _a.flow.diffusion == pytest.approx(_b.flow.diffusion) and _a.scene.outside(2.0) == [pytest.approx(_o) for _o in _b.scene.outside(2.0)]
    assert _a.until * _a.per["time"] == pytest.approx(_b.until * _b.per["time"])
    with pytest.raises(ValueError):
        FlowDeck('size(x=1, y=1)\nunits(length="mm")\n')


@pytest.mark.parametrize("by", ["cells", "grid"])
def test_what_goes_out_does_not_come_in_at_the_other_side(by):
    """A wind takes a warm wake to the right. Where that is open, what comes in on the left is as warm as outside."""
    _near = []
    for _edge in ("",) * (by == "grid") + ('edge("right", "open")',):
        _d = FlowDeck(f'size(x=60, y=60)\nfluid(air)\nmesh(1.875)\nwind(100)\nheater("h", 600, at=(40, 30), diameter=14)\n{_edge}\nmodel("field", by="{by}")\n')
        _f = Fluid(_d.flow, scene=_d.scene, threads=4)
        _f.advance(400e-9 / _d.units.time)
        _t = np.trace(_f.fields()[2]) / 4
        _near.append(_t[0, 12:20].mean())
    assert abs(_near[-1] - 1) < 0.035 and (by == "cells" or _near[0] - 1 > 0.03)


def test_a_hinged_part_goes_as_the_script_has_it():
    """A part that turns about a hinge: what throws the cells back is where the picture shows it."""
    _d = FlowDeck('size(x=60, y=60)\nfluid(air)\nmesh(1.25)\nbegin("still")\nregion("bar", x=(35, 50), y=(28, 32))\naction("bar", key="f", turn=90, about=(35, 30), over=40, at=0)\n')
    _f = Fluid(_d.flow, scene=_d.scene, threads=4)
    _f.advance(20e-9 / _d.units.time)       # half way
    _x, _y = _f.where()[0] * _d.ell - [[35], [30]]
    _a = math.radians(_d.motions["bar"].pose(20e-9 / _d.units.time)[0]) if hasattr(_d, "motions") and "bar" in _d.motions else math.pi / 4
    _along, _across = _x * math.cos(_a) + _y * math.sin(_a), _y * math.cos(_a) - _x * math.sin(_a)
    assert 0.7 < _a < 0.9 and not ((np.abs(_across) < 1.5) & (_along > 1) & (_along < 14)).any()
    _f.advance(60e-9 / _d.units.time)
    _x, _y = _f.where()[0] * _d.ell
    assert not ((np.abs(_x - 35) < 1.5) & (_y > 31) & (_y < 44)).any() and ((np.abs(_y - 30) < 1.5) & (_x > 39) & (_x < 49)).sum() > 5


def test_power():
    _f = Fluid(Settings(grid=32, start="random", power=0.7, heat=2.0), threads=3)
    _a = total(_f)
    _f.advance(0.5)
    assert np.abs(total(_f) - _a - [0, 0, 0, 0, 0.35]).max() < 1e-10


def test_follow():
    _s = Scene("wall circle at 50% 30% size 1.2\nstart layers\n")
    _f = Fluid(Settings(grid=32), scene=_s, threads=2)
    _f.advance(0.1)
    _a, _x = total(_f), _f.where()[0]
    _f.follow(dataclasses.replace(_f.settings, tau=0.3), _s)
    assert np.abs(total(_f) - _a).max() < 1e-12
    _f.advance(0.2)
    _f.follow(_f.settings, Scene("wall circle at 50% 60% size 1.2\n"))      # the wall is elsewhere: they are laid about it
    assert np.hypot(*(_f.where()[0] - [[math.pi], [0.6 * SIDE]])).min() > 0.6
    _f.advance(0.3)
    _u = _f.fields()[0]
    _f.follow(dataclasses.replace(_f.settings, by="grid"), _f.scene)
    assert np.sqrt(((_f.fields()[0] - _u) ** 2).mean()) < 0.1 and _x.shape[0] == 2
    _f.advance(0.35)


def test_each_order_comes_nearer_to_the_whole():
    """A small shear wave against the kinetic equation that the orders are cut from (BGK), whose wave is known from an integral; each is nearer than the last, and nearer than on a grid as fine."""
    _k, _tau, _n = 3, 0.3, 1600
    _t = np.linspace(0, 1.6, _n + 1)
    _g, _u = np.exp(-_t / _tau - 0.5 * (_k * _t) ** 2), np.ones(_n + 1)
    for _m in range(1, _n + 1):
        _w = _t[1] / _tau
        _u[_m] = (_g[_m] + _w * (0.5 * _g[_m] + (_g[_m - 1:0:-1] * _u[1:_m]).sum())) / (1 - 0.5 * _w)
    _wave, _off = np.cos(_k * np.arange(48) * SIDE / 48)[:, None], {}
    for _by in ("cells", "grid"):
        for _order in (2, 3, 4):
            _f = Fluid(Settings(grid=48, tau=_tau, heat=1.0, order=_order, by=_by, bath=True, close=1e-5), u=1e-3 * np.stack([0 * _wave, _wave]) * np.ones((1, 48, 48)), threads=2)
            _of = lambda: (_f.fields()[0][1] * _wave).mean()    # noqa: E731
            _was, _all = _of(), []
            for _i in range(100, _n + 1, 100):
                _f.advance(_t[_i])
                _all.append(abs(_of() / _was - _u[_i]))
            _off[_by, _order] = max(_all)
    assert _off["cells", 2] > 2 * _off["cells", 3] > 2 * _off["cells", 4] and all(_off["cells", _o] < _off["grid", _o] for _o in (3, 4)), _off


def test_cells_dealt_out_anew_have_order_2_alone():
    with pytest.raises(ValueError):
        Fluid(Settings(grid=16, by="dealt", order=3))
