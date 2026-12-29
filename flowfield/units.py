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
    """name; constant: R of a kilogram, J / (kg K); viscosity: kinematic, m^2 / s at 300 K and one atmosphere."""
    name: str
    constant: float
    viscosity: float


# dynamic viscosities at 300 K: CRC Handbook of Chemistry and Physics (18.5, 22.7, 20.0 uPa s), over the density of an ideal gas
GASES = {"air": Gas(say("air", "공기"), 287.05, 1.57e-5), "argon": Gas(say("argon", "아르곤"), 208.13, 1.40e-5), "helium": Gas(say("helium", "헬륨"), 2077.1, 1.23e-4)}


class Units:
    """How much one of the box is: velocity m/s, length m, time s, density kg/m^3, pressure Pa, warmth K."""

    def __init__(self, gas, damping, diffusion):
        self.gas, heat = GASES[gas], diffusion * damping
        _g = self.gas
        self.velocity = math.sqrt(_g.constant * ROOM / heat)
        self.length = _g.viscosity / (diffusion * self.velocity)
        self.time = self.length / self.velocity
        self.density = ATMOSPHERE / (_g.constant * ROOM)
        self.pressure = self.density * self.velocity**2
        self.warmth = ROOM / heat
        self.power = self.pressure / self.time
