"""The tree and its forms: what is written in a field is written in the script."""
import os
import re
import subprocess
import sys

import pytest
from m00nny_utils.simulator.trial import NoDisplay, display, emptied, on, use
from m00nny_utils.util import devices


def test_the_forms_write_the_script(tmp_path):
    try:
        with display() as number:
            done = subprocess.run([sys.executable, os.path.abspath(__file__)], env=on(number) | {"M00NNY_LANG": "en"}, capture_output=True, text=True, timeout=300)
    except NoDisplay as error:
        pytest.skip(str(error))
    assert done.returncode == 0, done.stdout + done.stderr


def user(w, until):
    def field(node, text):
        w.event("node", node, 0)
        w.event("field", text, 0)
        return w.settings.scene

    until(lambda: w.scene is not None, "the first script")
    assert {"units", "size", "fluid", "shapes", "circle:0", "edges", "edge@left", "wind", "model", "result"} <= {n.name for n in w.model.nodes}
    assert "mesh(3)" in field("mesh", "step\n3") and "diameter=9)" in field("circle:0", "diameter\n9") and "at=(16, 30)" in field("circle:0", "at\n16\n30")
    assert "temperature=350)" in field("fluid", "temperature\n350") and "temperature" not in field("fluid", "temperature\n").split("fluid")[1].split("\n")[0]
    assert "wind((150, 10))" in field("wind", "speed\n150\n10")
    before = w.settings.scene
    assert field("circle:0", "diameter\n-2") == before and field("circle:0", "diameter\n((") == before          # what the script would not take is not written
    w.event("add", "region", 0)
    assert 'region("region1"' in w.settings.scene and w.model.chosen == "region:0" and w.hand.held == ("region1", 0)
    w.event("remove", "region:0", 0)
    assert "region1" not in w.settings.scene
    w.event("field", "!remove", 0) if w.model.chosen == "wind" else None
    w.event("add", "edge@left", 0)
    assert 'edge("left", "open", along=(20, 40), pressure=1.2)' in w.settings.scene and w.scene.parts_of["left"][0][0] == (20, 40)
    assert 'edge("right", "open", pressure=1)' in field("edge@right", "pressure\n1")
    assert "compressible=False" in field("model", "compressible\n0") and "model(" not in field("model", "!remove")
    assert field("units", "temperature\n°C").count("°C") == 1 and abs(w.scene.at_kelvin - 300) < 1e-6
    w.event("node", "result", 0)
    assert not w.settings.cells
    w.event("field", "=cells\n1", 0)
    until(lambda: w.settings.cells and "control" not in w.status_line, "the cells to be shown")
    w.arrange("log=sub"), w.arrange("curves=right")
    until(lambda: "log=sub" in w.layout() and "curves=right" in w.layout(), "the panes where they were put")
    kept = w.layout()
    w.arrange("#tree=first")
    until(lambda: "log=below" in w.layout(), "the panes as at first")
    w.arrange(kept)
    order = lambda text: re.sub(r"[.0-9]+", "", text.split(";#subs")[0])         # noqa: E731
    until(lambda: order(w.layout()) == order(kept), "the panes as they were")
    wanted = devices._wanted
    w.event("sheet field", "precision\nsingle", 0)
    assert w.desk.set["precision"] == wanted["precision"] == "single"
    assert 'compute(precision="double")' in field("compute", "precision\ndouble") and wanted == {"device": "cpu", "precision": "double"}     # the script comes first
    assert "precision" not in field("compute", "precision\n") and wanted["precision"] == "single"
    w.event("sheet field", "labels\n1", 0), w.event("sheet field", "letters\nx", 0)
    assert w.desk.set["labels"] is True and w.desk.set["letters"] == 10.5
    for page in ("look", "editor", "panes", "compute"):
        w.event("sheet node", page, 0)
    emptied(w)


if __name__ == "__main__":
    from flowfield.deck import FlowProgram, Settings

    use(FlowProgram(), Settings(), user)
