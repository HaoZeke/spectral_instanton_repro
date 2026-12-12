"""Measure standalone anchor-only predictor construction, with counted fallback."""
from signed_replay import *
import sys
a=np.load('reference-bracket.npz'); ar=a['out']; zrows=a['zrows']
ss=np.linspace(0,4,33); phis=np.linspace(0,np.pi/3,5)
stride=int(sys.argv[1]) if len(sys.argv)>1 else 8
start=perf_counter(); out=[]; shares=0
for i,phi in enumerate(phis):
 v=(EB@np.array([np.cos(phi),np.sin(phi)]))*rth
 z=np.zeros_like(q); slope=np.zeros_like(q);ri=[]
 count=np.zeros(2,dtype=int); fallback=[]
 def advance(j0,j,z0,d0):
  t=q+ss[j]*v
  z=z0+d0*(ss[j]-ss[j0])
  f,gg=ef(t+z);count[0]+=1
  for k in range(12):
   if np.linalg.norm(gg,np.inf)<1e-10:
    D,C=components(t,z,v);count[1]+=1
    n,l=ldlval(D)
    if n==1 and gauge(t+z)[0]==fg0[0]:
     return z,(F@solve(D,-C,assume_a='sym',check_finite=False)).reshape(q.shape),f,l
    break
   D,C=components(t,z,v);count[1]+=1
   dz=(F@solve(D,-gg,assume_a='sym',check_finite=False)).reshape(q.shape)
   merit=np.linalg.norm(gg)
   accepted=False
   for m in range(10):
    zz=z+dz*2.**(-m); fnew,gn=ef(t+zz);count[0]+=1
    if np.linalg.norm(gn)<merit:
     f,gg,z,accepted=fnew,gn,zz,True;break
   if not accepted:break
  assert j-j0>1,(i,j0,j)
  m=(j+j0)//2;fallback.append(int(m))
  zm,dm,*_=advance(j0,m,z0,d0)
  return advance(m,j,zm,dm)
 for j in np.arange(0,33,stride):
  if j==0 and i>0:
   z=zcen.copy();slope=np.zeros_like(q) # Cross block exactly zero for center eigenbasis.
   ri.append([0,0]); shares+=1; continue
  before=count.copy()
  z,slope,f,l=advance(max(j-stride,0),j,z,slope)
  if j==0:zcen=z.copy()
  cost=(count-before).tolist()
  er=[abs(f-ar[i,j,0]),abs(l-ar[i,j,1]),np.linalg.norm(z-zrows[i,j,0])]
  print(i,j,cost,er,fallback,flush=True)
  ri.append(dict(cost=cost,errors=er,fallback=fallback.copy()))
 out.append(ri)
print('totals',np.sum([r['cost'] if isinstance(r,dict) else r for a in out for r in a],axis=0),shares,'time',perf_counter()-start,flush=True)
json.dump(dict(stride=stride,nodes=out,total=np.sum([r['cost'] if isinstance(r,dict) else r for a in out for r in a],axis=0).tolist(),shared=shares,time=perf_counter()-start),open('anchor-cost-%d.json'%stride,'w'),indent=2)
