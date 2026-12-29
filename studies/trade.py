"""python studies/trade.py out.jsonl grid seed ..: turbulence held up at the widest motions (power 0.1) at one viscosity (heat * tau =
0.024), the heat tensor slower and slower to become round; means of t = 6 to 12. The first line of a seed is Navier-Stokes."""
import json
import sys

from flowfield.fluid import Fluid, Settings
from flowfield.gradients import summary, trade

for seed in map(int, sys.argv[3:]):
    for tau in (0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
        t = tau or 0.02
        f = Fluid(Settings(gas=False, dimensions=3, grid=int(sys.argv[2]), start="random", power=0.1, bath=True, heat=0.024 / t, tau=t, seed=seed,
                           equation="field" if tau else "newton"), threads=8)
        rows = []
        for i in range(1, 49):
            f.advance(i / 4)
            if i >= 24:
                _, L, T = f.fields()
                m = f.measure()
                rows.append({**(trade(L, T) if tau else {}), **summary(L), "wi": tau * m["strain"] ** 0.5, "motion": m["motion"], "broken": m["broken"]})
        line = {"tau": tau, "grid": int(sys.argv[2]), "seed": seed} | {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        with open(sys.argv[1], "a") as file:
            file.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
