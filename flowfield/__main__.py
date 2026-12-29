"""python -m flowfield [settings]: a window, or with --picture / --table files and no window."""
import argparse
import csv
import sys

from m00nny_utils.util.params import add_arguments, from_namespace

from . import model


def main(argv=None):
    _parser = argparse.ArgumentParser(prog="flowfield", description="A fluid as its mean velocity and its heat tensor, which trade with each other.",
                                      formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _parser.add_argument("--picture", metavar="PNG", help="write the plane at the end to this file, without a window")
    _parser.add_argument("--table", metavar="CSV", help="write what was measured in time to this file, without a window")
    _parser.add_argument("--pixels", type=int, default=800, help="width and height of the picture")
    add_arguments(_parser, model.ProgramSettings)
    _arguments = _parser.parse_args(argv)
    try:
        _settings = from_namespace(model.ProgramSettings, _arguments)
        if not (_arguments.picture or _arguments.table):
            from .window import run
            return run(_settings)
        _fluid, _rows = model.story(_settings)
        if _arguments.picture:
            from m00nny_utils.gui.picture import render_field
            from m00nny_utils.util.png import save_png
            save_png(_arguments.picture, render_field(model.plane(_fluid, _settings.show, finer=3), _arguments.pixels, _arguments.pixels, model.SHOWN[_settings.show][5]))
            print("{}: {} .. {}".format(*(model.SHOWN[_settings.show][_i] for _i in (1, 2, 4))))
        if _arguments.table:
            with open(_arguments.table, "w", newline="") as f:
                _out = csv.DictWriter(f, _rows[0])
                _out.writeheader()
                _out.writerows(_rows)
        print(model.report(_rows))
    except (ValueError, OSError, RuntimeError, ImportError, FloatingPointError) as _error:
        print(f"flowfield: {_error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
