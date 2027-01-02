"""A deck means what the scene of lines in the numbers of the equation means, and says in µm and m/s what it is."""
import math
import os
import subprocess
import sys

import numpy as np
import pytest
from m00nny_utils.simulator.deck import DeckError
from m00nny_utils.simulator.trial import NoDisplay, display, on, use
from m00nny_utils.util.words import say

from flowfield.deck import EXAMPLES, FlowDeck, FlowProgram, Settings
from flowfield.fluid import Fluid
from flowfield.model import ProgramSettings
from flowfield.scene import Scene
from flowfield.units import GASES

SMALL = "size(60)\nmesh(1.25)\nfluid(air)\n"


def test_the_gas_and_the_length_settle_the_coefficients():
    _d = FlowDeck(SMALL + "wind(200)\n")
    assert _d.flow.grid == 48 and abs(_d.flow.heat - 2) < 1e-12
    assert abs(_d.units.length * 2 * math.pi - 60e-6) < 1e-15
    assert abs(_d.flow.diffusion * _d.units.velocity * _d.units.length / GASES["air"].viscosity - 1) < 1e-12
    assert abs(_d.scene.items[0].lead[0] * _d.units.velocity - 200) < 1e-9


def test_it_is_the_same_fluid_as_the_scene_of_lines():
    _deck = FlowDeck(SMALL + 'circle("post", at=(15.1, 30.1), diameter=9)\nregion("bar", x=(40.1, 44.1), y=(10.1, 20.1))\ntemperature("bar", 450)\nwind(150)\n')
    _u, _l = _deck.units.velocity, _deck.ell
    _lines = Scene(f"wind {150 / _u!r}\nwall circle at {15.1 / _l!r} {30.1 / _l!r} size {9 / _l!r}\nwall box at {42.1 / _l!r} {15.1 / _l!r} size {4 / _l!r} {10 / _l!r} heat 3\n")
    _a, _b = (Fluid(_deck.flow, scene=_s, threads=1) for _s in (_deck.scene, _lines))
    _a.advance(0.3), _b.advance(0.3)
    assert np.abs(_a.fields()[0] - _b.fields()[0]).max() < 1e-9 * np.abs(_b.fields()[0]).max()


def test_a_low_box_is_a_channel():
    _p = FlowProgram()
    _settings, _deck = _p.scene_of(Settings(scene="size(x=60, y=30)\nmesh(1.25)\nwind(50)\n", show="speed"))
    _p.ending = 2.0
    _state = _p.finish(_settings, _deck)
    _seen = _p.picture(_state, _settings, 1)
    assert _seen.shape == (24, 48) and _p.span(_state, _settings) == (0, 60, 0, 30)
    assert np.isfinite(_seen[2:-2]).all() and _state.fluid.solid[:, 30:42].min() > 0.99
    assert np.nanmedian(_seen[1]) < 0.7 * np.nanmedian(_seen[12])                 # it sticks to the walls


def test_what_turns_and_moves_is_told_in_real_numbers():
    _d = FlowDeck(SMALL + 'region("blade", x=(20, 40), y=(28, 32))\nturn("blade", 2)\ncircle("ball", at=(10, 10), diameter=5)\nmove("ball", (30, 0))\n')
    _blade, _ball = _d.scene.items
    assert abs(_blade.given["turning"] / (2 * math.pi) / (_d.units.time * 1e6) - 2) < 1e-9 and _d.scene.moves()
    assert abs(_ball.given["moving"][0] * _d.units.velocity - 30) < 1e-9
    _quarter = 1 / 8 / (_d.units.time * 1e6)                                 # two turns a µs: an eighth of a µs is a quarter turn
    _up = [np.array([30 / _d.ell]), np.array([38 / _d.ell])]
    assert not _d.scene._inside(_blade, _up, 0.0)[0] and _d.scene._inside(_blade, _up, _quarter)[0]


def test_the_beginning_is_in_metres_a_second():
    _d = FlowDeck(SMALL + "begin(lambda x, y: (100 * np.sin(2 * pi * y / 60), 0 * x))\n")
    _f = Fluid(_d.flow, scene=_d.scene, threads=1)
    assert abs(_f.fields()[0][0].max() * _d.units.velocity / 100 - 1) < 0.01       # as the cells say it at the places of the picture


@pytest.mark.parametrize("text,said", [("region('a')", "size"), ("size(60)\nwind(0)", "2"), ("size(60)\nmesh(0.01)", "512"), ("size(60)\ntemperature('b', 300)", "b"),
                                       ("size(60)\nfluid('mud')", "air"), ("size(x=60, y=59)", "y"), ("size(60)\nregion('a', x=(5, 2))", "2")])
def test_what_is_wrong_is_told(text, said):
    with pytest.raises(DeckError, match=said):
        FlowDeck(text)


@pytest.mark.parametrize("example", [_k for _k in EXAMPLES if _k != "own"])
def test_every_example_runs(example):
    _p = FlowProgram()
    _p.ending = 0.05
    _settings, _deck = _p.scene_of(Settings(example=example))
    _deck.flow = ProgramSettings(**{_k: getattr(_deck.flow, _k) for _k in ("medium", "damping", "diffusion", "gas", "equation", "order")}, grid=64)
    _state = _p.finish(_settings, _deck)
    for _show in _p.VIEWS:
        _settings.show = _show
        assert np.isfinite(_p.picture(_state, _settings, 1)).any() and _p.view(_state, _settings)
    assert "ns" in _p.report(_state, _settings) and _p.labels(_state, _settings) is not None and _p.curves(_state, _settings)


def test_a_file_without_a_window_and_the_old_lines(tmp_path):
    (tmp_path / "a.py").write_text(SMALL + 'circle("post", at=(15, 30), diameter=9)\nwind(200)\nrun(until=10)\n')
    (tmp_path / "a.txt").write_text("wind 1 0\nwall circle at 40% 50% size 1\ngrid 24\nuntil 0.2\n")
    for _name in ("a.py", "a.txt"):
        _run = subprocess.run([sys.executable, "-m", "flowfield", str(tmp_path / _name), "--picture", str(tmp_path / "a.png"), "--pixels", "64"], capture_output=True, text=True)
        assert _run.returncode == 0 and (tmp_path / "a.png").read_bytes()[:4] == b"\x89PNG", _run.stderr
        (tmp_path / "a.png").unlink()


def test_a_flap_goes_down_and_comes_back():
    sim = FlowProgram()
    settings, scene = sim.scene_of(Settings(scene=EXAMPLES["flap"].text.replace("mesh(1.5)", "mesh(1.6)").replace("over=80", "over=20")))
    seen, pushed = {}, 0
    for state, _ in sim.play(settings, scene, None):
        now = state.time * scene.units.time * 1e9
        if pushed == 0 and now > 5 or pushed == 1 and now > 40:
            seen[pushed] = np.array(state.fluid.solid)
            sim.push(state, scene, "flap")
            pushed += 1
        if pushed == 1 and now > 39:
            motion, _ = sim.motion(state, "flap")
            assert motion.pose(state.time)[0] == pytest.approx(-30)
        if now > 70:
            break
    assert np.abs(seen[1] - seen[0]).sum() > 2                              # what is solid is elsewhere
    assert np.allclose(state.fluid.solid, seen[0], atol=1e-6) and sim.motion(state, "flap")[0].pose(state.time)[0] == pytest.approx(0, abs=1e-9)


def test_the_window_runs_a_deck(tmp_path):
    shots = os.environ.get("FLOWFIELD_SHOTS") or tmp_path
    try:
        with display() as number:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), os.path.join(shots, "deck.png")], env=on(number), capture_output=True, text=True, timeout=300)
    except NoDisplay as error:
        pytest.skip(str(error))
    assert done.returncode == 0, done.stdout + done.stderr


def user(window, until):
    until(lambda: window.state and len(window.state.rows) > 5, "a fluid")
    until(lambda: "ns" in window.status_line, "its time")
    window.set("tool", "box", tell=True)
    until(lambda: window.settings.tool == "box", "the tool")
    for stage, x, y in (("begin", 40.0, 10.0), ("move", 45.0, 20.0), ("end", 45.0, 20.0)):
        window.pointed(stage, x, y)
    assert window.settings.scene.rstrip().splitlines()[-1] == 'region("drawn1", x=(40, 45), y=(10, 20))'
    until(lambda: window.state and any(r.name == "drawn1" for r in window.state.deck.regions), "the box in the fluid")
    window.set("tool", "erase", tell=True)
    until(lambda: window.settings.tool == "erase", "the eraser")
    window.pointed("begin", 42.0, 15.0), window.pointed("end", 42.0, 15.0)
    assert "drawn1" not in window.settings.scene
    window.write("sze(60)\n")
    until(lambda: "sze" in window.status_line, "what is wrong with the script")


if __name__ == "__main__":
    use(FlowProgram(), Settings(scene=SMALL + "wind(200)\n"), user, sys.argv[1])


def test_the_gas_has_its_own_numbers():
    from flowfield.units import GASES
    air, argon = (FlowDeck(f"size(60)\nfluid({g})\nwind(100)\n") for g in ("air", "argon"))
    assert air.flow.inner + 2 == 5 and argon.flow.inner + 2 == 3
    for deck, sound in ((air, 347), (argon, 322)):
        ways = deck.flow.inner + 2
        assert math.sqrt((1 + 2 / ways) * GASES[deck.gas].constant * 300) == pytest.approx(sound, rel=5e-3)
    hot = FlowDeck("size(60)\nfluid(air, temperature=600, pressure=0.5)\n")
    assert hot.units.density == pytest.approx(air.units.density / 4) and GASES["air"].viscous(600) == pytest.approx(5.21e-5, rel=0.03)     # tables: 52.1 mm^2/s
    with pytest.raises(DeckError, match="gold"):
        FlowDeck("size(60)\ngrains(5, wood, diameter=1)\n".replace("wood", "'wood'"))


def test_a_sweep_gives_the_force_of_each_angle():
    from m00nny_utils.simulator.sweep import collect
    sim = FlowProgram()
    settings, scene = sim.scene_of(Settings(scene=SMALL + 'a = sweep("angle", [0, 25])\nregion("w", x=(15, 30), y=(27, 33), round=1)\ntilt("w", -a)\nwind(100)\nrun(until=60)\n'))
    *_, last = collect(sim, settings, scene)
    (_, drag, _), (_, lift, _) = last.curves
    assert last.axes[1].endswith("(mN/m)") or last.axes[1].endswith("(N/m)")
    assert drag[0] > 0 and abs(lift[0]) < 0.08 * drag[0] and lift[1] > 0.1 * drag[1]      # cells so coarse do not lie alike above and below: 5 to 8 %, round or leaning


def test_the_force_is_the_momentum_over_the_time():
    """Twice as long a run of a flow that has settled does not double it."""
    sim, text = FlowProgram(), SMALL + 'circle("post", at=(20, 30), diameter=9)\nwind(100)\nrun(until={})\n'
    forces = []
    for until in (400, 800):
        settings, scene = sim.scene_of(Settings(scene=text.format(until)))
        forces.append(sim.settled(settings, scene, lambda: False).force[0])
    assert abs(forces[1] / forces[0] - 1) < 0.15


def test_the_cells_are_seen_and_the_grid_is_there_to_check_them():
    sim, many = FlowProgram(), {}
    for by in ("cells", "grid"):
        settings, scene = sim.scene_of(Settings(scene=SMALL + f'circle("c", at=(20, 30), diameter=10)\nwind(100)\nmodel("field", by="{by}")\n', cells=True))
        sim.ending = 0.05
        state = sim.finish(settings, scene)
        many[by] = sim.outlines(state, settings)
        assert (say("Gaussian cells", "가우시안 셀") in sim.report(state, settings)) == (by == "cells")
    assert many["grid"] is None and len(many["cells"]) > 6 * 1000 and many["cells"].shape[1] == 5
    with pytest.raises(DeckError):
        sim.scene_of(Settings(scene=SMALL + 'model("field", by="hand")\n'))
