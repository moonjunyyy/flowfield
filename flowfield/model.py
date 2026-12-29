"""What the program shows of a fluid: a plane of it, and its story in time."""
import dataclasses

import numpy as np
from m00nny_utils.util.params import param

from .fluid import Fluid, Settings

SHOWN = {"spin": "Vorticity", "warmth": "Heat, tr Theta / d, less its mean", "lopsided": "How far Theta is from round", "trade": "What the motion gives to the heat"}
CURVES = {"motion": "Motion", "warmth": "Heat gained", "information": "Information made"}


@dataclasses.dataclass
class ProgramSettings(Settings):
    until: float = param(10.0, low=0.1, high=1000.0, help="The time at which it stops")
    show: str = param("spin", choices=tuple(SHOWN), help="spin: vorticity; warmth: heat; lopsided: Theta out of round; trade: motion to heat")


def plane(fluid, show):
    """A picture (rows upward along the second axis, columns along the first); in three dimensions of the middle of the third."""
    _d = fluid.settings.dimensions
    _u, _L, _t = fluid.fields()
    if _d == 3:
        _cut = (..., fluid.settings.grid // 2)
        _L, _t = _L[_cut], None if _t is None else _t[_cut]
    if show == "spin":
        return (_L[1, 0] - _L[0, 1]).T
    _S = 0.5 * (_L + _L.swapaxes(0, 1))
    if _t is None:                              # what Theta would be for a viscosity
        _t = fluid.settings.heat * (np.eye(_d)[..., None, None] - 2 * fluid.settings.tau * _S)
    _round = np.einsum("ii...->...", _t) / _d
    if show == "warmth":
        return (_round - _round.mean()).T
    _out = _t - np.eye(_d)[..., None, None] * _round
    return (np.sqrt((_out**2).sum((0, 1))) / _round).T if show == "lopsided" else -(_out * _S).sum((0, 1)).T


def story(settings, seen=lambda fluid, rows: None, cancelled=lambda: False, times=200):
    """Runs the fluid to its end; seen(fluid, what was measured so far) after each part."""
    _fluid = Fluid(settings)
    _rows = [_fluid.measure()]
    seen(_fluid, _rows)
    for _i in range(1, times + 1):
        if cancelled():
            break
        _fluid.advance(settings.until * _i / times)
        _rows.append(_fluid.measure())
        seen(_fluid, _rows)
    return _fluid, _rows


def curves(rows):
    _t = np.array([_r["time"] for _r in rows])
    _of = {_k: np.array([_r[_k] for _r in rows]) for _k in CURVES}
    return [(_t, _of["motion"], CURVES["motion"])] + [(_t, _of[_k] - _of[_k][0], CURVES[_k]) for _k in ("warmth", "information")]


def report(rows):
    _a, _b = rows[0], rows[-1]
    _line = f"t = {_b['time']:.3g}   motion {_b['motion']:.4g}   heat {_b['warmth']:.4g}   energy {_b['motion'] + _b['warmth'] - _a['motion'] - _a['warmth']:+.1e}"
    return _line + (f"   Theta is no variance at {100 * _b['broken']:.2g} % of the places" if _b["broken"] else "")
