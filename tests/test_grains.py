"""Grains against what is known of one alone: how it is dragged, how a rod turns, what it is shaken with; and that nothing is lost between them and the fluid."""
import math

import numpy as np
import pytest

from flowfield.fluid import SIDE, Fluid, Settings
from flowfield.grains import Grains, Kind, times
from flowfield.model import Flowfield
from flowfield.native import native
from flowfield.scene import Scene, SceneError


def even(d, n, *u):
    """A fluid that goes everywhere alike, and its gradient."""
    return np.stack([np.full((n,) * d, float(v)) for v in u]), np.zeros((d, d, *(n,) * d))


@pytest.mark.parametrize("d", [2, 3])
def test_what_a_grain_reads_of_a_field_is_even_and_what_it_gives_is_all_of_it(d):
    n, places = 16, np.random.default_rng(1).random((50, d)) * SIDE
    x = np.meshgrid(*(np.arange(n) * SIDE / n,) * d, indexing="ij")
    out = np.empty((2, 50))
    native.gather(np.ascontiguousarray(np.stack([np.ones((n,) * d), np.sin(x[1])]).reshape(2, -1)), n, SIDE, places, out)
    assert np.allclose(out[0], 1) and np.allclose(out[1], np.sin(places[:, 1]), atol=0.03)
    given, field = np.random.default_rng(2).random((1, 50)), np.zeros((1, n**d))
    native.spread(given, n, SIDE, places, field)
    assert field.sum() == pytest.approx(given.sum())
    back = np.empty((1, 50))
    native.gather(field, n, SIDE, places, back)
    other = np.zeros((1, n**d))
    native.spread(back, n, SIDE, places, other)
    assert (other * field).sum() == pytest.approx((back**2).sum())      # the two are each other's transpose


@pytest.mark.parametrize("kind", [Kind(count=3, size=(0.3,)), Kind("rod", count=3, size=(0.8, 0.05))])
def test_a_grain_takes_the_velocity_of_the_fluid_in_its_time(kind):
    grains, nu = Grains([kind], 3, SIDE), 0.01
    grains.way[:] = [1.0, 0, 0]
    along, across, _ = times(kind, nu)
    u, slope = even(3, 16, 1, 1, 0)
    for _ in range(10):
        grains.advance(0.1, u, slope, nu)
    assert np.allclose(grains.going, [1 - math.exp(-1 / along), 1 - math.exp(-1 / across), 0], atol=0.02)
    if kind.shape == "ball":                    # Stokes: 6 pi nu a
        assert kind.density * 4 / 3 * math.pi * 0.15**3 / along == pytest.approx(6 * math.pi * nu * 0.15)
    else:
        assert 1.2 < along / across < 2          # twice only for an endless one


def test_a_grain_falls_as_fast_as_the_fluid_lets_it():
    kind = Kind(count=1, size=(0.2,), density=3.0, fall=(0.0, -2.0))
    grains = Grains([kind], 2, SIDE)
    for _ in range(400):
        grains.advance(0.005, *even(2, 16, 0, 0), 0.05)
    assert grains.going[0] == pytest.approx([0, -2 * (1 - 1 / 3) * times(kind, 0.05)[0]], rel=0.02)


def test_a_rod_tumbles_in_shear_as_jeffery_says():
    """Once round in 2 pi (r + 1 / r) / shear."""
    n, shear = 64, 1.0
    y = np.meshgrid(*(np.arange(n) * SIDE / n,) * 2, indexing="ij")[1]
    u, slope = np.zeros((2, n, n)), np.zeros((2, 2, n, n))
    u[0], slope[0, 1] = shear * np.sin(y), shear * np.cos(y)            # at y = 0 a shear that is nearly even
    grains, ratio = Grains([Kind("rod", count=1, size=(0.25, 0.05), density=1.0)], 2, SIDE), 5.0
    grains.at[:], grains.way[:] = [3.0, SIDE], [0.0, 1.0]
    turned, last = 0.0, math.pi / 2
    dt = 0.01
    for step in range(100000):
        grains.advance(dt, u, slope, 1.0)
        now = math.atan2(grains.way[0, 1], grains.way[0, 0])
        turned += (now - last + math.pi) % (2 * math.pi) - math.pi
        last = now
        if abs(turned) >= math.pi:
            break
    assert (step + 1) * dt == pytest.approx(math.pi * (ratio + 1 / ratio) / shear, rel=0.03) and turned < 0


def test_shaking_gives_each_direction_its_share():
    """k T / m of each, and a spread of the places as Einstein says."""
    kind = Kind(count=4000, size=(0.02,), density=1.0, shake=1e-6)
    grains, nu = Grains([kind], 2, SIDE), 0.01
    slow = times(kind, nu)[0]
    way = np.zeros_like(grains.at)
    grains._apart = lambda solid=None: 0
    for _ in range(400):
        was = grains.at.copy()
        grains.advance(2 * slow, *even(2, 8, 0, 0), nu)
        way += (grains.at - was + SIDE / 2) % SIDE - SIDE / 2
    assert (grains.going**2).mean() == pytest.approx(1e-6 / grains.mass[0], rel=0.05)
    assert (way**2).mean() == pytest.approx(2 * 1e-6 / grains.mass[0] * slow * 800 * slow, rel=0.06)         # though a step is two of its times


def test_grains_do_not_overlap_and_stay_out_of_walls():
    scene = Scene("wall circle at 50% 50% size 2\ngrains 15% ball size 0.2\ngrains 40 rod size 0.7 0.06\n")
    fluid = Fluid(Settings(grid=64, heat=2.0, tau=0.02, start="layers"), scene=scene)
    assert fluid.grains.crowded == 0
    for _ in range(2):
        fluid.advance(fluid.time + 0.5)
        g = fluid.grains
        beads = g.beads()
        far = beads[:, None] - beads[None]
        far = np.sqrt(((far - SIDE * np.round(far / SIDE)) ** 2).sum(-1)) / (g.radius[:, None] + g.radius[None])
        assert far[g.owner[:, None] != g.owner[None]].min() > 0.7
        assert np.hypot(*(beads - SIDE / 2).T).min() > 0.9


@pytest.mark.parametrize("gas", [False, True])
def test_what_the_grains_get_the_fluid_loses(gas):
    """Heavy grains begin still in a fluid that goes: both end together, and nothing of the momentum is lost."""
    fluid = Fluid(Settings(grid=32, heat=2.0, tau=0.05, gas=gas), scene=Scene("u = 1 + 0*x\ngrains 20% ball size 0.4 density 3\n"))
    fluid.grains.going[:] = 0

    def both():
        if gas:                                 # what is in the cells, and not what is looked at of them
            return fluid.measure()["along_x"] + (fluid.grains.mass * fluid.grains.going[:, 0]).sum() / SIDE**2
        rho = fluid.density()
        return (rho * fluid.fields()[0][0]).mean() + (fluid.grains.mass * fluid.grains.going[:, 0]).sum() / SIDE**2
    began = both()
    fluid.advance(3.0)
    assert began == pytest.approx(1.0, abs=1e-3) and both() == pytest.approx(began, abs=1e-6)
    heavy = fluid.grains.mass.sum() / SIDE**2
    assert fluid.fields()[0][0].mean() < 1 / (1 + 0.5 * heavy)


def test_lines_of_the_scene():
    scene = Scene("grains 200 ball size 0.1 density 2.2\ngrains 3% rod size 0.6 0.04 shake 0.001 fall 0 -1\n")
    assert scene.grains == (Kind("ball", 200, 0.0, (0.1,), 2.2), Kind("rod", 0, 0.03, (0.6, 0.04), 2.0, 0.001, (0.0, -1.0)))
    for wrong in ("grains", "grains 5 cube size 1", "grains 5 rod size 0.1", "grains 5 rod size 0.1 0.09", "grains 80% ball size 0.1", "grains 5 ball 0.1"):
        with pytest.raises(SceneError):
            Scene(wrong + "\n")


def test_the_program_carries_them_on(tmp_path):
    text = "start layers\ngrid 32\nheat 2\ntau 0.02\ngrains 30 rod size 0.8 0.08\n"
    assert Flowfield().main(["--scene", text, "--until", "0.2", "--picture", str(tmp_path / "a.png"), "--table", str(tmp_path / "a.csv"), "--pixels", "200"]) == 0
    assert "aligned" in (tmp_path / "a.csv").read_text().splitlines()[0]
    fluid = Fluid(Settings(grid=32), scene=Scene(text.replace("grid 32\nheat 2\ntau 0.02\n", "")))
    grains = fluid.grains
    fluid.follow(Settings(grid=32, tau=0.1), fluid.scene)
    assert fluid.grains is grains
    fluid.follow(Settings(grid=32, tau=0.1), Scene(""))
    assert fluid.grains is None
    fluid.advance(0.1)
