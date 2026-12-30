"""python flaps.py out.jsonl model mach reynolds swing [grid]: a gas of air (inner 3), Reynolds number of the chord 2; a wing (chord 2, wind 1) whose slat and flap swing out from t = 5 during `swing`;
the forces on it in time. Lengths in the box of side 2 pi. model: newton or field, both of the viscosity heat * tau; the wind comes in with the heat 1 / (1.4 mach^2), the wing keeps what it is given."""
import json, sys, time, math
import numpy as np
from flowfield.fluid import Fluid, Settings
from flowfield.scene import SIDE, STIFF, BLOWN, BAND, _smooth
out, model, mach, re, swing = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
heat = 1/(1.4*mach**2); tau = 2/re/heat
grid = int(sys.argv[6]) if len(sys.argv) > 6 else 192
import os
ALPHA, T0, FLAP, SLAT = math.radians(-4), float(os.environ.get("T0", 5)), math.radians(-35), math.radians(25)

def capsule(p, a, b, r):
    d = b - a; t = np.clip(((p[0]-a[0])*d[0]+(p[1]-a[1])*d[1])/(d@d), 0, 1)
    return (p[0]-a[0]-t*d[0])**2+(p[1]-a[1]-t*d[1])**2 < r*r

class Wing:
    now, settings = 0.0, {}
    def moves(self): return T0-0.01 < self.now < T0+swing+0.05
    def heat(self, places): return None
    def begin(self, places, usual): return np.stack([np.ones_like(places[0]), np.zeros_like(places[0])])
    def share(self, t):
        s = min(max((t-T0)/swing, 0), 1); return 0.5-0.5*math.cos(math.pi*s), (0.5*math.pi/swing*math.sin(math.pi*s) if 0 < s < 1 else 0.0)
    def holds(self, places, heat, t):
        cell = SIDE/places[0].shape[0]; e = lambda a: np.array([math.cos(a), math.sin(a)])
        centre = np.array([2.3, math.pi]); front, back = centre-0.65*e(ALPHA), centre+0.4*e(ALPHA)   # hinges; the wing between them
        q, rate = self.share(t); f, s = ALPHA+q*FLAP, ALPHA+math.pi+q*SLAT
        parts = [(front, back, 0.12, 0), (back, back+0.6*e(f), 0.07, rate*FLAP), (front, front+0.35*e(s), 0.07, rate*SLAT)]
        solid, vel = np.zeros(places[0].shape), np.zeros((2,*places[0].shape))
        for hinge, tip, r, w in parts:
            c = 0.0
            for dx in (-1/3, 0, 1/3):
                for dy in (-1/3, 0, 1/3): c = c+capsule((places[0]+dx*cell, places[1]+dy*cell), hinge, tip, r)
            c = _smooth(c/9.0); over = c > solid
            vel[0] = np.where(over, -w*(places[1]-hinge[1]), vel[0]); vel[1] = np.where(over, w*(places[0]-hinge[0]), vel[1]); solid = np.maximum(solid, c)
        x = places[0]/SIDE/BAND; band = np.where(x < 1, np.sin(np.pi*np.clip(x, 0, 1))**2, 0)*BLOWN
        self.r, self.v = solid*STIFF, vel
        return self.r+band, np.where(solid*STIFF >= band, vel, np.array([1.0, 0])[:, None, None]), np.where(solid*STIFF >= band, np.nan, heat), solid, solid*STIFF < band

w = Wing(); s = Settings(grid=grid, equation=model, heat=heat, tau=tau, gas=True, inner=3, start="still", by="grid")
f = Fluid(s, scene=w, threads=2); began = time.time(); rows = []; broken = far = 0
t = 0.0
while t < 10-1e-9:
    t = round(t+0.05, 6); w.now = t; f.advance(t)
    F = f.push()/0.05; m = f.measure(); broken = max(broken, m['broken']); far = max(far, m['mach']); rows.append([t, *map(float, F)])
line = dict(model=model, mach=mach, re=re, far=far, density=[m['least_density'], m['most_density']], heat=heat, tau=tau, swing=swing, grid=grid, broken=broken, seconds=round(time.time()-began), rows=rows)
open(out, "a").write(json.dumps(line)+"\n")
a = np.array(rows); m = lambda x, y, c: round(float(a[(a[:, 0] > x)&(a[:, 0] <= y), c].mean()), 4)
print(model, "mach", mach, "re", re, "tau", round(tau,5), "swing", swing, grid, "far", round(far,2), "| lift before", m(4, 5, 2), "during", m(5, 5+swing, 2), "peak", round(a[a[:,0]>5,2].max(),3), "after 1-2:", m(5+swing+1, 5+swing+2, 2), "| drag before", m(4, 5, 1), "during", m(5, 5+swing, 1), "| broken", broken, line["seconds"], "s", flush=True)
