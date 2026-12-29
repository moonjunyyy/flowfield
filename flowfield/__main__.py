"""python -m flowfield [script.py] [settings]: a window, or with --picture / --table files and no window.

python -m flowfield lines ..: the scene as lines of words (scene.py), in the numbers of the equation. A .txt of it is known by its name."""
import os
import sys

from .deck import FlowProgram
from .model import Flowfield


def main(argv=None):
    _words = list(sys.argv[1:] if argv is None else argv)
    if _words and _words[0] == "lines":
        return Flowfield().main(_words[1:])
    if _words and os.path.isfile(_words[0]):
        _words = ["--scene", *_words]
    _old = "--scene" in _words[:-1] and not _script(_words[_words.index("--scene") + 1])
    return (Flowfield() if _old else FlowProgram()).main(_words)


def _script(scene):
    """Whether it is a deck, or a file of one."""
    return "(" in scene.split("#")[0] or "\n" in scene and "size(" in scene if not os.path.isfile(scene) else scene.endswith(".py")


if __name__ == "__main__":
    sys.exit(main())
