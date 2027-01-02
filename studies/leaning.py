import sys,time
from flowfield.deck import FlowDeck
from flowfield.fluid import Fluid
m,l=float(sys.argv[1]),sys.argv[2]=="1"
d=FlowDeck(f'size(x=60, y=60)\nfluid(air)\nmesh({m})\ncircle("post", at=(20, 30), diameter=6)\nwind(100)\nmodel("field", lean={l})\n')
f=Fluid(d.flow,scene=d.scene,threads=1); a=time.process_time(); ns=1e-9/d.units.time; f.advance(350*ns); f.push(); f.advance(700*ns); U=100/d.units.velocity
print("cyl",m,l,"drag %.3f"%(f.push()[0]/(.5*U*U*6/d.ell*350*ns)),"%.1f s"%(time.process_time()-a),"uneven",f.measure()["uneven"],flush=True)
