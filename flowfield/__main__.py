"""python -m flowfield [settings]: a window, or with --picture / --table files and no window."""
import sys

from .model import Flowfield


def main(argv=None):
    return Flowfield().main(argv)


if __name__ == "__main__":
    sys.exit(main())
