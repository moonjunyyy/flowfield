"""One shear wave cos(k x): what share of the energy given to the heat comes back, against k sqrt(heat) tau (tau = 1); the equations
without D, with D, and the kinetic equation they are cut from (BGK), whose heat never gives back here."""
import numpy as np
from scipy.integrate import solve_ivp
def back(a):
    d=np.diff(a**2); return np.maximum(d,0).sum()/np.maximum(-d,0).sum()
print("    x   no D    with D   exact kinetic")
for x in (0.1,0.3,0.5,0.75,1,2,4,8):
    T=max(12/x**2 if x<.5 else 0, 12/x+6); n=6000; t=np.linspace(0,T,n+1); h=t[1]
    out=[]
    for D in (0, 2*x*x/(1+np.sqrt(3)*x)):
        s=solve_ivp(lambda _,y:[-x*y[1], x*y[0]-(1+D)*y[1]],[0,T],[1,0],t_eval=t,rtol=1e-10,atol=1e-13); out.append(back(s.y[0]))
    g=np.exp(-t-0.5*(x*t)**2); u=np.empty(n+1); u[0]=1
    for m in range(1,n+1): u[m]=(g[m]+h*(0.5*g[m]*u[0]+(g[m-1:0:-1]*u[1:m]).sum()))/(1-0.5*h)
    print(f"{x:6.2f} {out[0]:8.4f} {out[1]:8.4f} {back(u):10.2e}")
