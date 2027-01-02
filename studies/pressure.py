"""How static and moving pressure, and random and one-way motion, make up the whole: before a bar in a wind."""
import sys,numpy as np
from flowfield.deck import FlowDeck
from flowfield.fluid import Fluid
for lean in (False,True):
  for mesh in (1.875,1.25):
    d=FlowDeck(f'size(x=60, y=60)\nfluid(air)\nmesh({mesh})\ncircle("post", at=(20, 30), diameter=6)\nwind(100)\nmodel("field", lean={lean})\n')
    f=Fluid(d.flow,scene=d.scene); f.advance(350e-9/d.units.time); f.push(); U=100/d.units.velocity
    n=f.settings.grid; x=f.places[0][:,0]*d.ell; P=0; k=0
    for t in np.linspace(350,700,15)[1:]:
        f.advance(t*1e-9/d.units.time); rho=f.density(); u,_,th=f.fields(); p=rho*(th[0,0]+th[1,1])/2; q=rho*(u**2).sum(0)/2; P=P+np.stack([p,q]); k+=1
    p,q=P/k; j=n//2; far=p[0].mean(); c=.5*U*U
    drag=f.push()[0]/(c*6/d.ell*350e-9/d.units.time)
    m=f.measure()
    w=f.solid<.01
    print("lean",lean,mesh,"drag %.3f"%drag,"| on the middle line, over the wind's: x static moving whole:"," ".join("%.0f:%.2f+%.2f=%.2f"%(x[i],(p[i,j]-far)/c,q[i,j]/c,(p[i,j]-far+q[i,j])/c) for i in range(0,n) if x[i]<17.2)[-130:],"| behind %.2f"%((p[int(24.5/60*n),j]-far)/c),flush=True)
