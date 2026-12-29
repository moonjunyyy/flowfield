"""Opens the window on a display of its own that no one sees (Xvfb), uses it, and looks at what it drew.

FLOWFIELD_SHOTS=folder keeps its picture."""
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.abspath(__file__)


@pytest.fixture(scope="module")
def display():
    if not shutil.which("Xvfb"):
        pytest.skip("no Xvfb here")
    from m00nny_utils.gui.native import native
    if not native.HAS_WINDOWS:
        pytest.skip("m00nny_utils.gui was built without GTK")
    read, write = os.pipe()
    keys = os.environ.get("XKB_CONFIG_ROOT")
    server = subprocess.Popen(["Xvfb", "-displayfd", str(write), "-screen", "0", "1280x940x24", "-nolisten", "tcp",
                               *(["-xkbdir", keys] if keys else [])], pass_fds=[write], stderr=subprocess.DEVNULL)
    os.close(write)
    number = os.read(read, 16).decode().strip()     # empty if it ended without a display
    os.close(read)
    if not number:
        pytest.skip("Xvfb did not start")
    yield f":{number}"
    server.terminate()
    server.wait()


def test_the_window_plays_and_follows_its_controls(display, tmp_path):
    shots = os.environ.get("FLOWFIELD_SHOTS") or tmp_path
    environment = {**os.environ, "DISPLAY": display, "GDK_BACKEND": "x11", "LIBGL_ALWAYS_SOFTWARE": "1"}
    done = subprocess.run([sys.executable, HERE, os.path.join(shots, "window.png")], env=environment, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr


def use(path):
    """In a process of its own: a thread waits for the end, looks at something else, and starts another fluid."""
    import threading
    import time

    from flowfield.model import ProgramSettings
    from flowfield.window import Program

    class Watched(Program):
        looks = 0
        parts = property(lambda self: len(self._rows))

        def field(self, values):
            super().field(values)
            self.looks += 1

    window, failed = Watched(ProgramSettings(grid=32, until=2.0, scene="start layers\nheat 2\ntau 0.02\n")), []

    def until(condition, what, seconds=60):
        end = time.monotonic() + seconds
        while not condition():
            if time.monotonic() > end:
                raise TimeoutError(what)
            time.sleep(0.02)

    def user():
        try:
            until(lambda: window.parts == 41, "the end")
            looks = window.looks
            window.set("show", "trade", tell=True)
            until(lambda: window.looks > looks, "another look")
            assert window.parts == 41          # it did not begin again
            for order, show in ((3, "pressure"), (2, "density")):       # nothing the panel offers is refused
                window.set("order", order, tell=True), window.set("show", show, tell=True)
                until(lambda: window.settings.order == order and window._fluid.settings.order == order, "the order")
                time.sleep(0.3)
                assert window.status_line.startswith("t ="), window.status_line
            window.set("tau", 0.3, tell=True)
            until(lambda: "tau 0.3" in window.settings.scene, "the line of the scene that says tau")
            window.set("until", 3.0, tell=True)
            until(lambda: window.parts == 61, "the fluid going on")
            for stage, x, y in (("begin", 1.0, 1.0), ("move", 2.0, 2.0), ("end", 2.0, 2.0)):
                window.pointed(stage, x, y)
            assert window.settings.scene.endswith("wall line from 1.00 1.00 to 2.00 2.00 width 0.2\n") and window.settings.example == "own"
            window.set("tool", "erase", tell=True)
            until(lambda: window.settings.tool == "erase", "the tool")
            window.pointed("begin", 1.5, 1.5), window.pointed("end", 1.5, 1.5)
            assert "wall" not in window.settings.scene
            window.write("wal\n")
            until(lambda: "wal" in window.status_line, "what is wrong with the scene")
            window.set("example", "paddle", tell=True)
            until(lambda: "turning" in window.settings.scene and window.parts > 5 and window.parts < 61, "an example from its beginning")
            time.sleep(0.5)
            window.save(path)
            until(lambda: os.path.exists(path) and os.path.getsize(path) > 20000, "the picture of the window")
        except BaseException as error:
            failed.append(repr(error))
        finally:
            window.quit()

    thread = threading.Thread(target=user)
    thread.start()
    window.run()
    thread.join()
    if failed:
        sys.exit(failed[0])


if __name__ == "__main__":
    use(sys.argv[1])
