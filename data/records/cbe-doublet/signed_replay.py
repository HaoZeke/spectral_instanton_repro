"""True fixed discretization CBE signed residual replay. Not interval arithmetic."""
from continue_doublet import *
from scipy.linalg import cho_factor
from scipy.integrate import simpson
from time import perf_counter
def ef(t):
 e,gg=p._eval(t/M,1)
 return dt*(e.sum()+.5*np.sum(t*(K@t)))-s0,F.T@(dt*(gg/M+K@t)).ravel()
def components(t,z,v):
 hh=massh(p.hessians((t+z)/M))
 D=KT+dt*np.einsum('ndb,ndk,nkc->bc',Fv,hh,Fv,optimize=True)
 C=F.T@act_h(hh,v).ravel()
 return D,C
def solve_nodes():
 out=[]; zrows=[]; tt0=perf_counter()
 ss=np.linspace(0,4,33)
 for phi in np.linspace(0,np.pi/3,5):
  v=(EB@np.array([np.cos(phi),np.sin(phi)]))*rth
  z=np.zeros_like(q); arr=[]; zs=[]
  for s in ss:
   t=q+s*v; count=0
   while True:
    fs,gg=ef(t+z); count+=1
    D,C=components(t,z,v)
    if np.linalg.norm(gg,np.inf)<1e-10: break
    assert count < 10
    z+=(F@solve(D,-gg,assume_a='sym',check_finite=False)).reshape(q.shape)
   n,l=ldlval(D); assert n==1
   sg,lg=gauge(t+z);assert sg==fg0[0]
   arr.append([fs,l,lg,np.linalg.norm(gg,np.inf),count])
   zs.append(np.stack([z.copy(),(F@solve(D,-C,assume_a='sym',check_finite=False)).reshape(q.shape)]))
  print('ref angle',phi,'E/F',np.sum(np.array(arr)[:,4]),'secs',perf_counter()-tt0,flush=True)
  out.append(arr);zrows.append(zs)
 np.savez_compressed('reference-bracket.npz',out=out,zrows=zrows)
def replay():
 a=np.load('reference-bracket.npz'); ar=a['out']; zrows=a['zrows']
 ss=np.linspace(0,4,33); phis=np.linspace(0,np.pi/3,5)
 ld0=np.log(abs(lam[hard])).sum()
 def integral(v,args=None):
  if args is None:args=ar
  return simpson(simpson(v*ss[None,:],x=ss,axis=-1),x=phis)/(np.pi/3)
 ref=integral(np.exp(-ar[:,:,0]-.5*(ar[:,:,1]-ld0)+(ar[:,:,2]-fg0[1])))
 refaction=integral(np.exp(-ar[:,:,0]))
 print('refs',ref,refaction,'E/F+FD-equivalent',ar[:,:,4].sum(),flush=True)
 report={}
 for stride in [2,4,8,16]:
  data=np.zeros((len(phis),len(ss),12))
  for i,phi in enumerate(phis):
   v=(EB@np.array([np.cos(phi),np.sin(phi)]))*rth
   for j,s in enumerate(ss):
    a0=j//stride*stride
    if a0==j:
     fs=ar[i,j,0]; ld=ar[i,j,1]; lg=ar[i,j,2]
     data[i,j]=[fs,fs,fs,ld,lg,0,0,0,0,0,0,0]
     continue
    a1=a0+stride; h=(s-ss[a0])/(ss[a1]-ss[a0]); dS=ss[a1]-ss[a0]
    # Cubic Hermite uses derivatives already obtained at the anchors.
    z=((1+2*h)*(1-h)**2*zrows[i,a0,0]+h*(1-h)**2*dS*zrows[i,a0,1]+h*h*(3-2*h)*zrows[i,a1,0]+h*h*(h-1)*dS*zrows[i,a1,1])
    t=q+s*v+z
    fs,gp=ef(t)
    hg=gp/np.sqrt(abs(lam[hard]))
    # alpha=1 diagnostic only. Requires simultaneous block bounds;
    # recorded exact-root/trial directional lower ratios are not proof.
    ub=.5*hg[0]**2; lb=.5*np.dot(hg[1:],hg[1:])
    err=fs-ar[i,j,0]
    lu=(1-h)*ar[i,a0,1]+h*ar[i,a1,1]
    sg,lg=gauge(t); assert sg==fg0[0]
    zn=zrows[i,j,0]-z
    data[i,j]=[fs,fs-lb,fs+ub,lu,lg,lb,ub,err,np.linalg.norm(zn),np.linalg.norm(hg),np.linalg.norm(np.sqrt(abs(lam[hard]))*(F.T@zn.ravel())),h]
  mid=integral(np.exp(-data[:,:,0]-.5*(data[:,:,3]-ld0)+data[:,:,4]-fg0[1]))
  em=integral(np.exp(-data[:,:,0]))
  amlo=integral(np.exp(-data[:,:,2]));amhi=integral(np.exp(-data[:,:,1]))
  raw=data[:,:,7];lb=data[:,:,5];ub=data[:,:,6]
  arden=-.5*(data[:,:,3]-ar[:,:,1]);gdev=data[:,:,4]-ar[:,:,2]
  bad=(raw>lb+1e-11)|(raw< -ub-1e-11)
  ratio=np.where(raw>1e-11,raw/np.maximum(lb,1e-30),np.where(raw< -1e-11,-raw/np.maximum(ub,1e-30),0))
  r=dict(stride=stride,anchor_nodes=5*(32//stride+1),trial_nodes=5*(32-32//stride),anchor_EF_hess_calls=float(ar[:,::stride,4].sum()),harddet_gauge_integral=mid,rate_rel_error=mid/ref-1,action_rel_error=em/refaction-1,action_interval=[amlo,amhi],action_ref=refaction,action_rel_width=(amhi-amlo)/amlo,max_action_error=np.max(abs(raw)),max_amp_log_error=np.max(abs(arden)),max_gauge_log_error=np.max(abs(gdev)),action_interval_failures=int(bad.sum()),max_required_inflation=np.max(ratio),max_normalized_residual=np.max(data[:,:,9]),max_normalized_error=np.max(data[:,:,10]))
  report[stride]=r
  print(r,flush=True)
  np.save('replay-%s.npy'%stride,data)
 json.dump(report,open('signed-replay.json','w'),indent=2)
if __name__=='__main__':
 import sys
 if '--reference' in sys.argv: solve_nodes()
 replay()
