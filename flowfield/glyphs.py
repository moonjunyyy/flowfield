"""Small pictures for the panel: strokes in 0 .. 1, y upward: points, or (points, width, filled, colour)."""
import numpy as np

RED, BLUE, GREY = (0.78, 0.30, 0.24), (0.18, 0.44, 0.66), (0.55, 0.55, 0.58)


def _ring(x, y, a, b=None, lean=0.0, turn=2 * np.pi, start=0.0):
    _t = np.linspace(start, start + turn, 40)
    _p = np.stack([a * np.cos(_t), (a if b is None else b) * np.sin(_t)], -1)
    _c, _s = np.cos(lean), np.sin(lean)
    return _p @ [[_c, _s], [-_s, _c]] + [x, y]


def _arrow(x0, y0, x1, y1, color=None, width=1.6, head=0.12):
    _v = np.array([x1 - x0, y1 - y0], float)
    _v *= head / max(np.hypot(*_v), 1e-9)
    _side = np.array([-_v[1], _v[0]]) * 0.6
    _tip = np.array([x1, y1])
    return [([[x0, y0], [x1, y1]], width, False, color), ([_tip - _v + _side, _tip, _tip - _v - _side], width, False, color)]


def tau(value):
    """A stretched heat becoming round, from left to right: soon, or late."""
    _soon = 1.6 * (np.log10(value) + 2)         # at 0.01 at once, at 10 hardly
    _all = []
    for _i in range(4):
        _out = np.exp(-_i / max(0.25, _soon)) if _soon > 0 else float(_i == 0)
        _all.append((_ring(0.13 + 0.245 * _i, 0.5, 0.11 * (1 - 0.55 * _out), 0.11 * (1 + 2.6 * _out), -0.5), 1.5, False, RED if _out > 0.4 else GREY if _out < 0.12 else None))
    return _all


def heat(value):
    """How far the velocities spread about their mean."""
    _far = np.clip(0.16 + 0.14 * (np.log10(value) + 2), 0.12, 0.48)
    _all = [(_ring(0.5, 0.5, 0.03), 1, True, None)]
    for _i in range(8):
        _a = _i * np.pi / 4 + 0.2
        _l = _far * (1 if _i % 2 else 0.75)
        _all += _arrow(0.5 + 0.05 * np.cos(_a), 0.5 + 0.05 * np.sin(_a), 0.5 + _l * np.cos(_a), 0.5 + _l * np.sin(_a), RED if _far > 0.33 else None, 1.3, 0.07)
    return _all


def _swirl(x, y, size, color, way=1):
    _t = np.linspace(0, 2.6 * np.pi, 50)
    _r = size * (0.15 + 0.85 * _t / _t[-1])
    _p = np.stack([x + way * _r * np.cos(_t), y + _r * np.sin(_t)], -1)
    return [(_p, 1.7, False, color), *_arrow(*_p[-3], *_p[-1], color, 1.7, 0.1)[1:]]


def show(choice):
    if choice == "speed":
        return _arrow(0.1, 0.78, 0.42, 0.78) + _arrow(0.1, 0.5, 0.66, 0.5) + _arrow(0.1, 0.22, 0.92, 0.22)
    if choice == "spin":
        return _swirl(0.28, 0.5, 0.2, RED) + _swirl(0.73, 0.5, 0.2, BLUE, -1)
    if choice == "warmth":
        return [(_ring(0.35, 0.5, 0.27), 1, True, (0.95, 0.72, 0.62)), (_ring(0.35, 0.5, 0.15), 1, True, RED), (_ring(0.8, 0.5, 0.13), 1, True, BLUE)]
    if choice == "pressure":
        return [_s for _a in np.arange(4) * np.pi / 2 for _s in _arrow(0.5 + 0.46 * np.cos(_a), 0.5 + 0.46 * np.sin(_a), 0.5 + 0.2 * np.cos(_a), 0.5 + 0.2 * np.sin(_a), RED)] + [(_ring(0.5, 0.5, 0.13), 1, True, GREY)]
    if choice == "density":
        return [(_ring(_x, _y, 0.045), 1, True, None) for _x, _y in ((0.1, 0.25), (0.1, 0.75), (0.3, 0.5), (0.52, 0.2), (0.52, 0.5), (0.52, 0.8), (0.66, 0.35), (0.66, 0.65), (0.8, 0.2), (0.8, 0.5), (0.8, 0.8), (0.92, 0.35), (0.92, 0.65))]
    if choice == "lopsided":
        return [(_ring(0.5, 0.5, 0.42, 0.17, 0.6), 1.8, False, RED), (_ring(0.5, 0.5, 0.17), 1.2, False, GREY)]
    return _swirl(0.22, 0.55, 0.16, None) + _arrow(0.45, 0.62, 0.68, 0.62, RED) + _arrow(0.68, 0.4, 0.45, 0.4, BLUE) + [(_ring(0.85, 0.52, 0.12), 1, True, RED)]


def _wind(*rows):
    return [_s for _y in rows for _s in _arrow(0.02, _y, 0.24, _y, BLUE, 1.4, 0.08)]


def _wave(y, color, size=0.09, start=0.0, end=1.0):
    _x = np.linspace(start, end, 40)
    return (np.stack([_x, y + size * np.sin(4 * np.pi * _x)], -1), 1.5, False, color)


def example(choice):
    if choice == "ball":
        return _wind(0.7, 0.3) + [(_ring(0.42, 0.5, 0.13), 1, True, None), _wave(0.62, RED, 0.07, 0.58), _wave(0.38, BLUE, 0.07, 0.58)]
    if choice == "pipe":
        _x = np.linspace(0, 1, 40)
        _y = 0.17 * np.exp(-((_x - 0.5) / 0.16) ** 2)
        return [(np.concatenate([np.stack([_x, 0.72 - _y], -1), [[1, 1], [0, 1]]]), 1, True, GREY), (np.concatenate([np.stack([_x, 0.28 + _y], -1), [[1, 0], [0, 0]]]), 1, True, GREY),
                *_arrow(0.1, 0.5, 0.9, 0.5, BLUE)]
    if choice == "paddle":
        return [([[0.27, 0.34], [0.66, 0.78], [0.73, 0.71], [0.34, 0.27]], 1, True, None), (_ring(0.5, 0.52, 0.42, turn=1.6, start=0.2), 1.6, False, RED), *_arrow(0.13, 0.75, 0.08, 0.55, RED)[1:]]
    if choice == "heater":
        return _wind(0.7, 0.3) + [(_ring(0.42, 0.5, 0.12), 1, True, RED), _wave(0.6, RED, 0.04, 0.6), _wave(0.5, RED, 0.04, 0.6), _wave(0.4, RED, 0.04, 0.6)]
    if choice == "layers":
        return _arrow(0.1, 0.75, 0.9, 0.75, RED) + [_wave(0.5, None)] + _arrow(0.9, 0.25, 0.1, 0.25, BLUE)
    if choice == "random":
        return _swirl(0.27, 0.7, 0.19, RED) + _swirl(0.74, 0.62, 0.14, BLUE, -1) + _swirl(0.42, 0.24, 0.13, BLUE, -1) + _swirl(0.8, 0.22, 0.1, RED)
    if choice == "vortices":
        return _swirl(0.26, 0.74, 0.17, RED) + _swirl(0.74, 0.74, 0.17, BLUE, -1) + _swirl(0.26, 0.26, 0.17, BLUE, -1) + _swirl(0.74, 0.26, 0.17, RED)
    return _pen()


def _pen():
    return [([[0.2, 0.2], [0.26, 0.38], [0.72, 0.84], [0.84, 0.72], [0.38, 0.26], [0.2, 0.2]], 1.6), ([[0.26, 0.38], [0.38, 0.26]], 1.6)]


def tool(choice):
    if choice == "line":
        return [([[0.15, 0.25], [0.85, 0.75]], 6)]
    if choice == "circle":
        return [(_ring(0.5, 0.5, 0.3), 1, True, None)]
    if choice == "box":
        return [([[0.2, 0.28], [0.8, 0.28], [0.8, 0.72], [0.2, 0.72]], 1, True, None)]
    if choice == "flow":
        return [(_ring(0.42, 0.5, 0.34), 1.2, False, GREY), *_arrow(0.2, 0.5, 0.9, 0.5, BLUE, 2.4, 0.18)]
    if choice == "heat":
        return [(_ring(0.5, 0.5, 0.34), 1, True, (0.95, 0.72, 0.62)), (_ring(0.5, 0.5, 0.18), 1, True, RED)]
    return [([[0.22, 0.22], [0.78, 0.78]], 3, False, RED), ([[0.22, 0.78], [0.78, 0.22]], 3, False, RED)]
