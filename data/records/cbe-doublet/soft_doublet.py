"""Third/fourth-order C3v doublet reduction, plus independent hard stationarity."""
from symmetry import *
from scipy.special import i0e,erfc
from scipy.integrate import quad
import time
H0=matrix(massh(p.evaluate(x,2)[2]));lam,W=eigh(H0,check_finite=False)
bb=B.reshape(N*d,-1)
er,tr,cp,R=cyclic()[0];er1,mp,MR=mirror(tr,cp,R)
E=(bb@W[:,1:3]).reshape(N,d,2)
m=np.column_stack([apply(E[:,:,i],mp,MR).ravel() for i in range(2)])
_,P=eigh(E.reshape(N*d,2).T@m)
EB=E@P[:,::-1]
hard=np.r_[0,np.arange(3,len(lam))]
F=bb@W[:,hard]
Finv=F/lam[hard][None,:]
lamsoft=float(np.mean(lam[1:3]))
rth=1/np.sqrt(lamsoft)
s0=dt*(p.energies(x).sum()+.5*np.sum(q*(K@q)))
def g(t):return dt*(p.gradients(t/M)/M+K@t)
def S(t):return dt*(p.energies(t/M).sum()+.5*np.sum(t*(K@t)))-s0
def hv(v):return (Finv@(F.T@v.ravel())).reshape(N,d)
def hardg(t):return F.T@g(t).ravel()
g0=g(q)
def samplejet(theta,h):
 v=EB@np.array([np.cos(theta),np.sin(theta)])
 gp,gp2,gm,gm2=[g(q+m*h*v) for m in [1,2,-1,-2]]
 # 5-point D^2 action gradient and 4-point third gradient derivative.
 T=(-gp2+16*gp-30*g0+16*gm-gm2)/(12*h*h)
 Q=(-gm2+2*gm-2*gp+gp2)/(2*h**3)
 bare=np.sum(Q*v); relax=-3*np.sum(T*hv(T))
 return dict(theta=float(theta),h=float(h),third=float(np.sum(T*v)),D4_bare=float(bare),D4_relax=float(relax),D4_effective=float(bare+relax))
def relax(theta,r):
 v=EB@np.array([np.cos(theta),np.sin(theta)])
 t=q+r*v
 z=0*t
 residual=[]
 for k in range(16):
  gg=hardg(t+z); n=np.linalg.norm(gg,np.inf);residual.append(float(n))
  if n<1e-10:break
  zz=(Finv@gg).reshape(N,d);z-=zz
  if len(residual)>2 and residual[-1]>4*residual[-2]:break
 return dict(theta=float(theta),r=float(r),iterations=k,hard_error=residual[-1],unrelaxed=float(S(t)),relaxed=float(S(t+z)),displacement=float(np.linalg.norm(z)),residual=residual)
def normal_form(k,c,l,target):
 # Scaled r=s/sqrt(l) with l>0 for observed case.
 a=.5; g=abs(c)/l**1.5; b=k/l**2
 if b<=0:return None
 # Choose an explicit range where the quartic dominates the cubic and use erfc.
 # s>=2g/b implies b s^4-g s^3 >= (b/2)s^4, independently of quadratic.
 R=max(2*g/b,(-2*np.log(target)/b)**.25)
 val,err=quad(lambda s: s*np.exp(-a*s*s-b*s**4+g*s**3)*i0e(g*s**3),0,R,epsabs=target,epsrel=target)
 rem=np.sqrt(np.pi)/(4*np.sqrt(b/2))*erfc(np.sqrt(b/2)*R**2)
 return dict(scaled_cubic=g,scaled_quartic=b,radius=R,quartic_to_harmonic=val,estimated_quad_err=err,analytic_tail=rem)
if __name__=='__main__':
 t=time.perf_counter();jt=[]
 for k in [3,4,5,6,7]:
  js=[samplejet(theta,rth/2**k) for theta in np.arange(12)*np.pi/6];jt.append(js)
  print(k,[(float(max(abs(j[key]) for j in js)),float(min(j[key] for j in js))) for key in ['third','D4_bare','D4_relax','D4_effective']],flush=True)
 f=jt[-2];sm=jt[-1]
 eff=np.mean([v['D4_effective'] for v in sm])
 # D4 error leading O(h^2); use h and 2h refinement.
 ex=(4*eff-np.mean([v['D4_effective'] for v in f]))/3
 cubic=float(sm[0]['third']/6)
 quartic=float(ex/24)
 pred=lambda r,t:.5*lamsoft*r*r+cubic*np.cos(3*t)*r**3+quartic*r**4
 check=[relax(phi,rth*s) for s in [.03125,.0625,.125,.25,.5,1,1.5,2] for phi in [0,np.pi/6,np.pi/3]]
 for j in check:
  j['normal_form']=float(pred(j['r'],j['theta']));j['difference']=j['relaxed']-j['normal_form']
  print('curve',{k:j[k] for k in ['theta','r','hard_error','relaxed','normal_form','difference']},flush=True)
 out=dict(lambda_soft=lamsoft,r_thermal=rth,cubic=cubic,quartic=quartic,hard_min_pos=float(lam[3]),hard_negative=float(lam[0]),projected_stationarity=float(np.linalg.norm(bb.T@g0.ravel(),np.inf)),scaled_cubic=cubic*rth**3,scaled_quartic=quartic*rth**4,outer=normal_form(quartic,cubic,lamsoft,1e-12),jet=jt,curve=check,seconds=time.perf_counter()-t)
 print({k:v for k,v in out.items() if k not in ['jet','curve']},flush=True)
 json.dump(out,open('soft-doublet.json','w'),indent=2)
