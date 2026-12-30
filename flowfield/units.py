"""What the numbers of the box are in metres, seconds and kelvins, when it is read as a gas.

The equation has no size of its own. A gas has two numbers that settle it: the variance of its velocities R T, which is `heat` here, and its
kinematic viscosity, which is the diffusion coefficient of momentum here (heat = diffusion x damping). So the box is as long, and a velocity of 1 as fast, as they say:

    velocity = sqrt(R T / heat)        length = viscosity / (diffusion velocity)        time = length / velocity
"""
import math
from typing import NamedTuple

from m00nny_utils.util.words import say

ATMOSPHERE, ROOM = 101325.0, 300.0              # Pa, K


class Gas(NamedTuple):
    """name; constant: R of a kilogram, J / (kg K); viscosity: kinematic, m^2 / s at 300 K and one atmosphere; sutherland: K, of how that
    changes with the temperature; ways: in which one molecule keeps heat, 3 of them its flight."""
    name: str
    constant: float
    viscosity: float
    sutherland: float
    ways: int

    def viscous(self, temperature=ROOM, pressure=1.0):
        """Kinematic viscosity, m^2 / s; pressure in atmospheres. Sutherland's formula: good to a few per cent from 200 to 1500 K."""
        _t = temperature / ROOM
        return self.viscosity * _t**1.5 * (ROOM + self.sutherland) / (temperature + self.sutherland) * _t / pressure       # over a density that goes as p / T


# dynamic viscosities at 300 K: CRC Handbook of Chemistry and Physics (18.5, 22.7, 20.0 uPa s), over the density of an ideal gas
GASES = {"air": Gas(say("air", "공기"), 287.05, 1.57e-5, 110.4, 5), "argon": Gas(say("argon", "아르곤"), 208.13, 1.40e-5, 144.4, 3), "helium": Gas(say("helium", "헬륨"), 2077.1, 1.23e-4, 79.4, 3)}

SCALES = {                                      # what a script may be written in: how much of m, s, m/s, atm, turns/s each is; a temperature is (by, what 0 is in K)
    "length": {"nm": 1e-9, "µm": 1e-6, "mm": 1e-3, "cm": 1e-2, "m": 1.0}, "time": {"ps": 1e-12, "ns": 1e-9, "µs": 1e-6, "ms": 1e-3, "s": 1.0},
    "velocity": {"mm/s": 1e-3, "cm/s": 1e-2, "m/s": 1.0, "km/h": 1 / 3.6, "km/s": 1e3}, "temperature": {"K": (1.0, 0.0), "°C": (1.0, 273.15)},
    "pressure": {"atm": 1.0, "bar": 1e5 / ATMOSPHERE, "MPa": 1e6 / ATMOSPHERE, "kPa": 1e3 / ATMOSPHERE, "Pa": 1 / ATMOSPHERE, "Torr": 1 / 760},
    "rotation": {"1/µs": 1e6, "1/ms": 1e3, "1/s": 1.0, "rpm": 1 / 60}}
USUAL = {"length": "µm", "time": "ns", "velocity": "m/s", "temperature": "K", "pressure": "atm", "rotation": "1/µs"}


class Units:
    """How much one of the box is: velocity m/s, length m, time s, density kg/m^3, pressure Pa, warmth K."""

    def __init__(self, gas, damping, diffusion, temperature=ROOM, pressure=1.0):
        self.gas, heat = GASES[gas], diffusion * damping
        _g = self.gas
        self.temperature = temperature
        self.velocity = math.sqrt(_g.constant * temperature / heat)
        self.length = _g.viscous(temperature, pressure) / (diffusion * self.velocity)
        self.time = self.length / self.velocity
        self.density = pressure * ATMOSPHERE / (_g.constant * temperature)
        self.pressure = self.density * self.velocity**2
        self.warmth = temperature / heat
        self.power = self.pressure / self.time
