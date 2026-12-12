"""Known true stationary chart coordinates for offline observation design.
Their energies and Hessians must be withheld from the learner."""
from continue_doublet import *
rs=list(np.arange(.5,4.01,.5))
ts=[0.,np.pi/3]
out=[q.copy()];rsout=[0.];tsout=[0.];rows=[]
for theta in ts:
 z=np.zeros_like(q);v=EB@np.array([np.cos(theta),np.sin(theta)])
 for rr in np.linspace(.125,4.,32):
  t=q+rr*rth*v
  for k in range(12):
   err=np.linalg.norm(hardg(t+z),np.inf)
   if err<1e-10:break
   z1=step(t,z,1e-10)
   if np.all(z1==z):break
   z=z1
  if rr in rs:
   assert err<1e-9,err
   out.append(t+z);rsout.append(rr);tsout.append(theta)
   rows.append([theta,rr,err])
np.savez('disk-pwl-geometry.npz',q=out,s=rsout,t=tsout,F=F,kin=[.5*dt*np.sum(a*(K@a)) for a in out])
print(rows)
