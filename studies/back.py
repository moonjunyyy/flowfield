"""python studies/back.py out.jsonl grid seed cut|no-cut heat:tau ..: what the heat gives back to the motion, with the heat and tau moved
apart; turbulence held up at the widest motions (power 0.1), the heat held from outside; means of t = 6 to 12."""
import json
import sys
import time

from flowfield.fluid import Fluid, Settings
from flowfield.gradients import summary, trade

out, grid, seed, cut = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "cut"
for heat, tau in (map(float, pair.split(":")) for pair in sys.argv[5:]):
    began = time.time()
    f = Fluid(Settings(gas=False, dimensions=3, grid=grid, start="random", power=0.1, bath=True, heat=heat, tau=tau, seed=seed, cut=cut, close=1e-3), threads=8)
    rows, line = [], {"grid": grid, "seed": seed, "cut": cut, "heat": heat, "tau": tau}
    try:
        for i in range(1, 25):
            f.advance(i / 2)
            if i >= 12:
                _, L, T = f.fields()
                m = f.measure()
                k = (m["spin"] / (2 * m["motion"])) ** 0.5      # the wave number of the motions
                rows.append({**trade(L, T), **summary(L), "reach": k * tau * heat**0.5, "wi": tau * m["strain"] ** 0.5, "motion": m["motion"], "broken": m["broken"], "turns": m["turns"]})
    except (FloatingPointError, RuntimeError) as error:
        line["stopped"] = str(error)
    line |= {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]} if rows else {}
    line["seconds"] = round(time.time() - began, 1)
    with open(out, "a") as file:
        file.write(json.dumps(line) + "\n")
    print(json.dumps(line), flush=True)
