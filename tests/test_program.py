import csv
import subprocess
import sys

import numpy as np
import pytest

from flowfield import model
from flowfield.gradients import invariants, summary, trade
from flowfield.fluid import Fluid, Settings


def run(*arguments):
    return subprocess.run([sys.executable, "-m", "flowfield", "lines", *map(str, arguments)], capture_output=True, text=True)


def test_without_a_window(tmp_path):
    _run = run("--grid", 24, "--until", 0.5, "--picture", tmp_path / "a.png", "--table", tmp_path / "a.csv", "--pixels", 64)
    assert _run.returncode == 0, _run.stderr
    assert (tmp_path / "a.png").read_bytes()[:4] == b"\x89PNG"
    with open(tmp_path / "a.csv") as f:
        _rows = list(csv.DictReader(f))
    assert abs(sum(float(_rows[-1][_k]) - float(_rows[0][_k]) for _k in ("motion", "warmth"))) < 1e-6


@pytest.mark.parametrize("dimensions,equation", [(2, "field"), (2, "newton"), (3, "field"), (3, "newton")])
@pytest.mark.parametrize("show", model.VIEWS)
def test_every_picture(dimensions, equation, show):
    _f = Fluid(model.ProgramSettings(dimensions=dimensions, grid=16, equation=equation, start="random"), threads=1)
    _f.advance(0.02)
    _p = model.plane(_f, show)
    assert _p.shape == (16, 16) and np.isfinite(_p).all()


def test_a_viscosity_only_gives():
    _f = Fluid(Settings(dimensions=3, grid=16, start="random", gas=False), threads=1)
    _L = _f.fields()[1]
    _t = np.eye(3)[..., None, None, None] - 0.1 * (_L + _L.swapaxes(0, 1))
    _trade = trade(_L, _t)
    assert abs(_trade["tied"] - 1) < 1e-12 and _trade["returned"] == 0


def test_a_turning_place_and_a_stretched_one():
    _turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]], float)[..., None]
    _Q, _R = invariants(_turn)
    assert abs(_Q[0] - 1) < 1e-14 and _R[0] == 0
    assert summary((_turn + np.diag([-0.1, -0.1, 0.2])[..., None]))["stretched vortices (Q>0, R<0)"] == 1


def test_a_scene_without_a_window(tmp_path):
    (tmp_path / "a.txt").write_text("wind 1 0\nwall circle at 40% 50% size 1\ntau 0.1\n")
    _run = run("--scene", tmp_path / "a.txt", "--grid", 24, "--until", 0.2, "--picture", tmp_path / "a.png", "--show", "speed", "--order", 3, "--pixels", 64)
    assert _run.returncode == 0, _run.stderr
    assert run("--scene", "wal\n", "--until", 0.1, "--table", tmp_path / "b.csv").returncode == 2


def test_specks_go_with_the_fluid():
    from m00nny_utils.simulator.tracers import KEPT, Tracers
    _t = Tracers(0.0, 2 * np.pi, 50)
    _t._age[:] = 0
    _before = _t._trail[-1].copy()
    _t.move(np.stack([np.full((16, 16), 0.5), np.zeros((16, 16))]), None, 0.2)
    _moved = _t._trail[-1] - _before
    assert np.allclose(np.where(_moved[:, 0] < -1, _moved[:, 0] + 2 * np.pi, _moved[:, 0]), 0.1) and np.allclose(_moved[:, 1], 0)
    assert _t.segments().shape == (50 * (KEPT - 1), 5)


def test_units_of_air():
    """The heat of the box is R T, and heat times tau its viscosity."""
    from flowfield.units import ROOM, Units
    u = Units("air", 250.0, 0.008)
    assert abs(2.0 * u.velocity**2 / (287.05 * ROOM) - 1) < 1e-12 and abs(2.0 * 0.004 * u.velocity * u.length / 1.57e-5 - 1) < 1e-12
    assert abs(2.0 * u.pressure / 101325 - 1) < 1e-12 and 50e-6 < 2 * 3.14159 * u.length < 70e-6


def test_what_earlier_versions_wrote():
    """tau and heat are the same fluid as their coefficients; a place that is warmed is no coefficient."""
    from flowfield.model import ProgramSettings, scene_of
    s, scene = scene_of(ProgramSettings(scene="tau 0.02\nheat 2  # warm\nheat 6 circle at 50% 50% size 1\n"))
    assert abs(s.tau - 0.02) < 1e-12 and abs(s.heat - 2) < 1e-12 and len(scene.items) == 1
    s, _ = scene_of(ProgramSettings(scene="damping 100\ndiffusion 0.03\n"))
    assert abs(s.heat - 3) < 1e-12 and abs(s.tau - 0.01) < 1e-12
