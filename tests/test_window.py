"""Opens the window on a display of its own that no one sees (Xvfb), uses it, and looks at what it drew.

FLOWFIELD_SHOTS=folder keeps its picture."""
import os
import subprocess
import sys
import time

import pytest
from m00nny_utils.simulator.trial import NoDisplay, display, on, use


def test_the_window_plays_and_follows_its_controls(tmp_path):
    shots = os.environ.get("FLOWFIELD_SHOTS") or tmp_path
    try:
        with display() as number:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), os.path.join(shots, "window.png")], env=on(number), capture_output=True, text=True, timeout=300)
    except NoDisplay as error:
        pytest.skip(str(error))
    assert done.returncode == 0, done.stdout + done.stderr


def user(window, until):
    """Waits for the end, looks at something else, and starts another fluid."""
    until(lambda: window.state and len(window.state.rows) == 41, "the end")
    looks = window.fields
    window.set("show", "trade", tell=True)
    until(lambda: window.fields > looks, "another look")
    assert len(window.state.rows) == 41          # it did not begin again
    for order, show in ((3, "pressure"), (2, "density")):       # nothing the panel offers is refused
        window.set("order", order, tell=True), window.set("show", show, tell=True)
        until(lambda: window.settings.order == order and window.state.fluid.settings.order == order, "the order")
        time.sleep(0.3)
        assert "t = " in window.status_line and "µm" in window.status_line, window.status_line
    window.set("damping", 3.5, tell=True)
    until(lambda: "damping 3.5" in window.settings.scene, "the line of the scene that says it")
    window.set("until", 3.0, tell=True)
    until(lambda: len(window.state.rows) == 61, "the fluid going on")
    for stage, x, y in (("begin", 1.0, 1.0), ("move", 2.0, 2.0), ("end", 2.0, 2.0)):
        window.pointed(stage, x, y)
    assert window.settings.scene.endswith("wall line from 1.00 1.00 to 2.00 2.00 width 0.20\n") and window.settings.example == "own"
    window.set("tool", "erase", tell=True)
    until(lambda: window.settings.tool == "erase", "the tool")
    window.pointed("begin", 1.5, 1.5), window.pointed("end", 1.5, 1.5)
    assert "wall" not in window.settings.scene
    window.write("wal\n")
    until(lambda: "wal" in window.status_line, "what is wrong with the scene")
    window.set("example", "paddle", tell=True)
    until(lambda: "turning" in window.settings.scene and window.state and len(window.state.rows) > 5 and len(window.state.rows) < 61, "an example from its beginning")


if __name__ == "__main__":
    from flowfield.model import Flowfield, ProgramSettings

    use(Flowfield(), ProgramSettings(grid=32, until=2.0, scene="start layers\nheat 2\ntau 0.02\n"), user, sys.argv[1])
