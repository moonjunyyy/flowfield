"""The small pictures of the panel that only this program shows (m00nny_utils.simulator.glyphs has the rest)."""
import numpy as np
from m00nny_utils.simulator.glyphs import tool as standard  # noqa: F401
from m00nny_utils.simulator.glyphs import BLUE, GREY, RED, arrow, pen, ring, swirl, wave, wind


def tau(value):
    """A stretched heat becoming round, from left to right: soon, or late."""
    _soon = 1.6 * (np.log10(value) + 2)         # at 0.01 at once, at 10 hardly
    _all = []
    for _i in range(4):
        _out = np.exp(-_i / max(0.25, _soon)) if _soon > 0 else float(_i == 0)
        _all.append((ring(0.13 + 0.245 * _i, 0.5, 0.11 * (1 - 0.55 * _out), 0.11 * (1 + 2.6 * _out), -0.5), 1.5, False, RED if _out > 0.4 else GREY if _out < 0.12 else None))
    return _all


def heat(value):
    """How far the velocities spread about their mean."""
    _far = np.clip(0.16 + 0.14 * (np.log10(value) + 2), 0.12, 0.48)
    _all = [(ring(0.5, 0.5, 0.03), 1, True, None)]
    for _i in range(8):
        _a = _i * np.pi / 4 + 0.2
        _l = _far * (1 if _i % 2 else 0.75)
        _all += arrow(0.5 + 0.05 * np.cos(_a), 0.5 + 0.05 * np.sin(_a), 0.5 + _l * np.cos(_a), 0.5 + _l * np.sin(_a), RED if _far > 0.33 else None, 1.3, 0.07)
    return _all


def show(choice):
    if choice == "grains":
        return [(ring(_x, _y, 0.07), 1, True, None) for _x, _y in ((0.25, 0.3), (0.45, 0.42), (0.36, 0.6), (0.62, 0.3), (0.78, 0.72))]
    if choice == "speed":
        return arrow(0.1, 0.78, 0.42, 0.78) + arrow(0.1, 0.5, 0.66, 0.5) + arrow(0.1, 0.22, 0.92, 0.22)
    if choice == "spin":
        return swirl(0.28, 0.5, 0.2, RED) + swirl(0.73, 0.5, 0.2, BLUE, -1)
    if choice == "warmth":
        return [(ring(0.35, 0.5, 0.27), 1, True, (0.95, 0.72, 0.62)), (ring(0.35, 0.5, 0.15), 1, True, RED), (ring(0.8, 0.5, 0.13), 1, True, BLUE)]
    if choice == "pressure":
        return [_s for _a in np.arange(4) * np.pi / 2 for _s in arrow(0.5 + 0.46 * np.cos(_a), 0.5 + 0.46 * np.sin(_a), 0.5 + 0.2 * np.cos(_a), 0.5 + 0.2 * np.sin(_a), RED)] + [(ring(0.5, 0.5, 0.13), 1, True, GREY)]
    if choice == "density":
        return [(ring(_x, _y, 0.045), 1, True, None) for _x, _y in ((0.1, 0.25), (0.1, 0.75), (0.3, 0.5), (0.52, 0.2), (0.52, 0.5), (0.52, 0.8), (0.66, 0.35), (0.66, 0.65), (0.8, 0.2), (0.8, 0.5), (0.8, 0.8), (0.92, 0.35), (0.92, 0.65))]
    if choice == "lopsided":
        return [(ring(0.5, 0.5, 0.42, 0.17, 0.6), 1.8, False, RED), (ring(0.5, 0.5, 0.17), 1.2, False, GREY)]
    return swirl(0.22, 0.55, 0.16, None) + arrow(0.45, 0.62, 0.68, 0.62, RED) + arrow(0.68, 0.4, 0.45, 0.4, BLUE) + [(ring(0.85, 0.52, 0.12), 1, True, RED)]


def example(choice):
    if choice == "ink":
        return [([[0.08, 0.35], [0.4, 0.55]], 2.2), ([[0.3, 0.8], [0.62, 0.7]], 2.2), ([[0.55, 0.25], [0.92, 0.3]], 2.2), (ring(0.2, 0.68, 0.06), 1, True, RED), (ring(0.72, 0.52, 0.06), 1, True, RED), (ring(0.45, 0.2, 0.06), 1, True, RED)]
    if choice == "ball":
        return wind(0.7, 0.3) + [(ring(0.42, 0.5, 0.13), 1, True, None), wave(0.62, RED, 0.07, 0.58), wave(0.38, BLUE, 0.07, 0.58)]
    if choice == "pipe":
        _x = np.linspace(0, 1, 40)
        _y = 0.17 * np.exp(-((_x - 0.5) / 0.16) ** 2)
        return [(np.concatenate([np.stack([_x, 0.72 - _y], -1), [[1, 1], [0, 1]]]), 1, True, GREY), (np.concatenate([np.stack([_x, 0.28 + _y], -1), [[1, 0], [0, 0]]]), 1, True, GREY),
                *arrow(0.1, 0.5, 0.9, 0.5, BLUE)]
    if choice == "paddle":
        return [([[0.27, 0.34], [0.66, 0.78], [0.73, 0.71], [0.34, 0.27]], 1, True, None), (ring(0.5, 0.52, 0.42, turn=1.6, start=0.2), 1.6, False, RED), *arrow(0.13, 0.75, 0.08, 0.55, RED)[1:]]
    if choice == "heater":
        return wind(0.7, 0.3) + [(ring(0.42, 0.5, 0.12), 1, True, RED), wave(0.6, RED, 0.04, 0.6), wave(0.5, RED, 0.04, 0.6), wave(0.4, RED, 0.04, 0.6)]
    if choice == "layers":
        return arrow(0.1, 0.75, 0.9, 0.75, RED) + [wave(0.5, None)] + arrow(0.9, 0.25, 0.1, 0.25, BLUE)
    if choice == "random":
        return swirl(0.27, 0.7, 0.19, RED) + swirl(0.74, 0.62, 0.14, BLUE, -1) + swirl(0.42, 0.24, 0.13, BLUE, -1) + swirl(0.8, 0.22, 0.1, RED)
    if choice == "vortices":
        return swirl(0.26, 0.74, 0.17, RED) + swirl(0.74, 0.74, 0.17, BLUE, -1) + swirl(0.26, 0.26, 0.17, BLUE, -1) + swirl(0.74, 0.26, 0.17, RED)
    return pen()
