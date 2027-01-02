"""Gaussian cells that give each other what goes over their edges (csrc/across.inl) beside those dealt out anew and the grid: how far a shear wave is from that of BGK, and the time of 0.5 on one thread."""
import time

import numpy as np

from flowfield.fluid import Fluid, Settings

k,tau,n=3,.3,1600
t=np.linspace(0,1.6,n+1); g,u=np.exp(-t/tau-.5*(k*t)**2),np.ones(n+1)
for m in range(1,n+1):
    w=t[1]/tau; u[m]=(g[m]+w*(.5*g[m]+(g[m-1:0:-1]*u[1:m]).sum()))/(1-.5*w)
def off(o,by,G=48):
    x=np.arange(G)*2*np.pi/G; v=np.zeros((2,G,G)); v[1]=1e-3*np.cos(k*x)[:,None]
    f=Fluid(Settings(dimensions=2,grid=G,tau=tau,heat=1.,order=o,by=by,bath=True,close=1e-5),u=v,threads=1); z=[]; a0=(f.fields()[0][1]*np.cos(k*x)[:,None]).mean()
    for i in range(100,n+1,100): f.advance(t[i],dt=float(1)); z.append(abs((f.fields()[0][1]*np.cos(k*x)[:,None]).mean()/a0-u[i]))
    return max(z)
def took(o,by,G=64,lean=True):
    f=Fluid(Settings(grid=G,order=o,by=by,start="layers",lean=lean),threads=1); f.advance(.05); a=time.time(); f.advance(.55); return time.time()-a
for dims, grid in ((2, 64), (3, 16)):
    for by, orders in (("cells", (2, 3, 4)), ("dealt", (2,)), ("grid", (2, 3, 4))):
        for o in orders:
            f = Fluid(Settings(dimensions=dims, grid=grid, order=o, by=by, start="layers"), threads=1)
            f.advance(0.05)
            began = time.time()
            f.advance(0.55)
            print(dims, by, o, f"time {time.time() - began:.2f}", f"off {off(o, by):.4f}" if dims == 2 else "", flush=True)
