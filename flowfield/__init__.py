"""A fluid as its mean velocity and its heat tensor, which trade with each other."""
import m00nny_utils

__version__ = "0.14.0"
NEEDS = (1, 11)                                 # of m00nny_utils: as pyproject.toml asks for it

_has = getattr(m00nny_utils, "__version__", "1.0.0")
if tuple(map(int, _has.split(".")[:2])) < NEEDS:        # before something new is asked for and fails with a word of Python's
    raise ImportError(f"flowfield needs m00nny_utils {'.'.join(map(str, NEEDS))} or newer, and {m00nny_utils.__file__} is {_has}: "
                      "bring in its tag (git push --tags), then uv lock --upgrade-package m00nny-utils && uv sync")
