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
