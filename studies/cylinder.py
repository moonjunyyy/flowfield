"""The drag of a round bar in a wind of air, by Gaussian cells or by the grid: how it settles with the size of a cell, and what it takes.
    python studies/cylinder.py out.jsonl cells 1.875        out, by (cells | lean: laid by the velocity too | dealt: dealt out anew | grid), size of a cell in µm, 2 or 3 dimensions, diameter in µm, ns"""
import json
import math
import sys
import time

from flowfield.deck import FlowDeck
from flowfield.fluid import Fluid

out, by, mesh, dimensions, wide = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2, float(sys.argv[5]) if len(sys.argv) > 5 else 6.0
wind, until = 100.0, float(sys.argv[6]) * 1e-9 if len(sys.argv) > 6 else 700e-9
deck = FlowDeck(f'size(x=60, y=60{", z=60" if dimensions == 3 else ""})\nfluid(air)\nmesh({mesh})\nmodel("field", by="{by if by in ("grid", "dealt") else "cells"}", lean={by == "lean"})\n'
                f'circle("post", at=(20, 30), diameter={wide})\nwind({wind})\n')
fluid = Fluid(deck.flow, scene=deck.scene)
until /= deck.units.time
cpu, began = time.process_time(), time.time()
fluid.advance(until / 2)
fluid.push()
fluid.advance(until)                            # the mean of the second half
speed = wind / deck.units.velocity
drag = float(fluid.push()[0]) / (0.5 * speed**2 * wide / deck.ell * (2 * math.pi if dimensions == 3 else 1) * until / 2)
line = dict(by=by, mesh=mesh, dimensions=dimensions, wide=wide, ns=round(until * deck.units.time * 1e9), many=int(fluid.where()[0].shape[1]) if fluid.cells else deck.flow.grid**dimensions, drag=round(drag, 4), cpu=round(time.process_time() - cpu, 1), seconds=round(time.time() - began, 1))
print(line, flush=True)
with open(out, "a") as file:
    file.write(json.dumps(line) + "\n")
