"""Offline CBE disk acquisition with fixed, true-relaxed design geometries.
Learners get this chart but none of its withheld aggregate outputs. A common
57-gradient Gate start and same raw two-point menu for each policy.
"""
from gatecurv_soft import *
from scipy.special import logsumexp
from scipy.linalg import eigvalsh
from numpy.polynomial.legendre import leggauss
from symmetry import K as K_ring
from symmetry import cyclic,mirror
_,tr,p0,R0=cyclic()[0]
_,p1,R1=mirror(tr,p0,R0)
def repr_mat(p,r):
 X=np.eye(d).reshape(6,3,d)[p]
 return np.einsum('ijk,jl->ilk',X,r).reshape(d,d)
G=repr_mat(p0,R0);J=repr_mat(p1,R1)
group=[np.linalg.matrix_power(G,k) for k in range(3)]+[J@np.linalg.matrix_power(G,k) for k in range(3)]
def project_h(h):return sum(U@h@U.T for U in group)/6
from functools import lru_cache

DG=np.load('disk-geometry.npz'); qd=DG['q'];s=DG['s'];t=DG['t'];F=DG['F'];kin=DG['kin']
kHard=dt*F.T@(K_ring@F.reshape(N,-1)).reshape(N*d,-1)
Fn=F.reshape(N,d,-1)
ZZ=qd.reshape(-1,d)/M
# The four off-center action points define a least-squares feature jet.
X=s[1:,None]**np.array([2,3,4])[None,:]
X[:,1]*=np.cos(3*t[1:])
fit=np.linalg.pinv(X)
W=np.zeros((4,len(s)))
W[0,0]=-1
W[1:,1:]=fit
W[1:,0]=-fit.sum(1)
Wbig=np.repeat(dt*W,N,axis=1)
assert np.max(abs(fit@X-np.eye(3)))<1e-14

def hard_matrix(h):return kHard+dt*np.einsum('ndb,ndk,nkc->bc',Fn,h,Fn,optimize=True)
def start(n):
 g=new(seed);seen=list(x[seed]);acc=[]
 for _ in range((n-len(seed))//8):
  pts,_=batch(g,'ward-soft-fixed',8,seen)
  g.collect_true(pts);g.model.set_length_scale(g.model.length_scale);g.fits+=1;seen.extend(pts);acc.append(pts)
 return g,seen,acc
def clone(acc):
 g=new(seed);seen=list(x[seed])
 for pts in acc:
  g.collect_true(pts);g.model.set_length_scale(g.model.length_scale);g.fits+=1;seen.extend(pts)
 return g,seen

def hook(g):
 hp=g.mean_pes(x,2)
 h=project_h(ward.ward(hp[1],massh(hp[2])))
 D=hard_matrix(h);e,V=eigh(D,check_finite=False)
 nneg=int(sum(e<0));print('anchor hard index, extremes',nneg,e[:5],flush=True);assert nneg==1
 Fv=F@V
 G=np.einsum('ndb,nkb,b->ndk',Fv.reshape(N,d,-1),Fv.reshape(N,d,-1),1/e,optimize=True)
 AA,b=ward_fun((-dt/2*G)[None])
 const=np.r_[-.5*np.log(abs(e)).sum()+.5*len(e)-.5*np.sum((V/e[None,:])*(kHard@V)),np.zeros(3)]
 # Gate covariance applies to residual about its saddle Taylor model.
 # Restore deterministic mean to every energy and contracted Hessian/gradient.
 z=g.to_z(ZZ);eq,gq=g._quadratic(z)
 const+=W@(kin+dt*eq.reshape(len(s),N).sum(1))
 const[0]+=np.einsum('tijk,jk->',AA,g.h_z)+np.einsum('tid,id->',b,gq[:N])
 return AA,b,const

def mixed_cov(v,w):
 rr=v[:,None,:]-w[None,:,:]
 k=np.exp(-.5*np.einsum('ijd,ijd->ij',rr,rr))
 G=np.concatenate([k[:,:,None],k[:,:,None]*rr],axis=2)
 return G.reshape(len(v),-1)
def ecov(v,w):
 rr=v[:,None,:]-w[None,:,:]
 return np.exp(-.5*np.einsum('ijd,ijd->ij',rr,rr))
def props(g,A,b,const,pts):
 m=g.model;ell=m.length_scale;wg=g.to_z(ZZ)/ell;w0=g.to_z(x)/ell;wp=g.to_z(pts)/ell
 A=A/ell**2;b=b/ell;c=np.zeros(A.shape[:2]);chol=np.tril(m._chol)
 def ab(w):
  B=Wbig@mixed_cov(wg,w)
  B[0]+=fun_cross(w0,w,A,b,c)[0]
  return B
 T=ab(m._w);U=solve_triangular(chol,T.T,lower=True,check_finite=False)
 M=Wbig@ecov(wg,wg)@Wbig.T
 Q=fun_cross(w0,wg,A,b,c)[0,::d+1]@Wbig.T
 M[0,:]+=Q;M[:,0]+=Q;M[0,0]+=fun_self(w0,A,b,c).item()
 S=m.sigma2*(M-U.T@U);S=(S+S.T)/2
 # Roundoff scale from a cancellation bound for a difference of two Gram matrices.
 z,R=eigh(S);tau=64*np.finfo(float).eps*m.sigma2*np.linalg.norm(M,2)
 if min(z)<-tau:raise ValueError(('invalid target posterior PSD',z,tau))
 S=(R*np.maximum(z,0))@R.T
 Ctr=cross(wp,m._w);Csol=solve_triangular(chol,Ctr.T,lower=True,check_finite=False)
 Q=ab(wp)-U.T@Csol
 K=cross(wp,wp)-Csol.T@Csol;K.flat[::len(K)+1]+=m.jitter
 return T@m._alpha+const,S,Q,K,Ctr

@lru_cache(None)
def rule(rad,n=24,nang=10):
 t,w=leggauss(n);v,z=leggauss(nang)
 ss=rad*(t+1)/2;θ=(v+1)*np.pi/6
 f=np.array(np.broadcast_arrays(np.ones((n,nang)),-ss[:,None]**2,-ss[:,None]**3*np.cos(3*θ),-ss[:,None]**4)).reshape(4,-1).T
 logs=np.log((w[:,None]*z[None,:]*rad/4*ss[:,None]).ravel())
 return f,logs
def risk(mu,Σ,C,rad):
 f,logs=rule(rad)
 a=logs+f@mu+.5*np.sum((f@Σ)*f,axis=1)
 return logsumexp(a[:,None]+a[None,:]+f@C@f.T)
def means(mu,Σ,rad):
 f,logs=rule(rad)
 out=logs+f@mu
 return float(logsumexp(out)),float(logsumexp(out+.5*np.sum((f@Σ)*f,axis=1)))
def candidates(g,seen):
 pairs=[];desc=[]
 _,_,V=form(g,True)
 for i in np.arange(0,33,4):
  for j in [1,2]:
   v=V[i,:,j];v/=np.linalg.norm(v)
   pairs.append(np.array([x[i]+.35*v/M,x[i]-.35*v/M]));desc.append(['local',int(i),j])
  for a,b in [(1,3),(2,4)]:
   pairs.append(qd[[a,b],i]/M);desc.append(['disk',int(i),a])
 result=[];D=[]
 for pp,m in zip(pairs,desc):
  if np.linalg.norm(pp[0]-pp[1])<1e-9:continue
  if min(np.linalg.norm(pp[:,None]-np.array(seen)[None,:,:],axis=-1).ravel(),default=1.)<1e-9:continue
  result.append(pp);D.append(m)
 return np.array(result),D
def select(g,A,b,const,seen,mode,rad,report):
 pts,desc=candidates(g,seen);mu,S,Q,K,_=props(g,A,b,const,pts.reshape(-1,d))
 # n=24×10 product quadrature. Compute each matrix product via rank <=4.
 f,logs=rule(rad)
 a=logs+f@mu+.5*np.sum((f@S)*f,axis=1)
 A0=a[:,None]+a[None,:]
 p=np.exp(a-logsumexp(a));linear=p@f
 X0=np.zeros_like(S);keep=np.arange(len(K)).reshape(len(pts),-1);picked=[];idx=[];sc0=[]
 for it in range(4):
  score=-np.inf;take=-1;Tbest=None
  for j,ix in enumerate(keep):
   if j in idx:continue
   T=cholesky(K[np.ix_(ix,ix)],lower=True,check_finite=False)
   V=solve_triangular(T,Q[:,ix].T,lower=True,check_finite=False)
   dC=g.model.sigma2*(V.T@V)
   C=X0+dC
   if mode=='exact':v=logsumexp(A0+(f@C)@f.T)
   elif mode=='diag':v=logsumexp(A0+(f*np.diag(C))@f.T)
   elif mode=='linear':v=linear@dC@linear
   else:v=dC[1,1]
   if it==0:
    sc0.append([desc[j],float(logsumexp(A0+(f@C)@f.T)),float(logsumexp(A0+(f*np.diag(C))@f.T)),float(dC[1,1])])
   if v>score:score=v;take=j;Tbest=T
  idx.append(take);picked.append([*desc[take],float(score)])
  ix=keep[take];U=solve_triangular(Tbest,K[ix],lower=True,check_finite=False)
  V=solve_triangular(Tbest,Q[:,ix].T,lower=True,check_finite=False)
  X0+=g.model.sigma2*(V.T@V)
  Q-=V.T@U;K-=U.T@U
 if report:
  raw0=float(logsumexp(A0));raw1=float(logsumexp(A0+f@S@f.T))
  return pts[idx].reshape(-1,d),picked,[mu.tolist(),S.tolist(),sc0,raw0,raw1]
 return pts[idx].reshape(-1,d),picked,None

def reference():
 from scipy.integrate import simpson
 from continue_doublet import ldlval
 true_e=dt*p.energies(ZZ).reshape(len(qd),N).sum(1)
 H=hard_matrix(massh(p.hessians(x)));n,d=ldlval(H);assert n==1
 arr=np.array([-d/2,0.,0.,0.])+W@(true_e+kin)
 rows=json.load(open('continue-fine.json'))
 val={}
 for rad in [.5,1.,2.,4.]:
  r=[[v for v in aa if v['s']<=rad] for aa in rows]
  sr=np.array([v['s'] for v in r[0]]);th=np.array([aa[0]['angle'] for aa in r])
  y=np.array([[v['S'] for v in row] for row in r])
  val[str(rad)]=float(np.log(simpson(simpson(sr*np.exp(-y),x=sr,axis=1),x=th)/(th[-1]-th[0])))
 return arr,val

def outcome(g,A,b,const,ref,picks,diagnostic):
 mu,S,*_=props(g,A,b,const,x[:1]);true,vals=ref
 n=int(sum(eigvalsh(matrix(project_h(ward.ward(g.mean_pes(x,2)[1],massh(g.mean_pes(x,2)[2])))))<0))
 out={}
 for rad in [.5,1.,2.,4.]:
  v,m=means(mu,S,rad)
  # Reference puts hard amplitude at center. Exact holdout soft action on disk, no hard-factor tail.
  tr=true[0]+vals[str(rad)]
  out[str(rad)]=dict(log_point_error=float(v-tr),log_predictive_error=float(m-tr),
                    log_soft_fit_bias=float(means(true,np.zeros((4,4)),rad)[0]-tr))
 return dict(calls=g.gradient,nneg=n,disks=out,mean=mu.tolist(),covariance=S.tolist(),picks=picks,diagnostic=diagnostic)

if __name__=='__main__':
 g,seen,acc=start(57);A,b,const=hook(g);ref=reference()
 m0=props(g,A,b,const,x[:1])[0]
 H0=hard_matrix(project_h(ward.ward(g.mean_pes(x,2)[1],massh(g.mean_pes(x,2)[2]))));L0=-np.linalg.slogdet(H0)[1]/2-kin[0]-dt*g.mean_pes(x,0)[0].sum()
 print('anchor identity',m0[0]-L0,flush=True)
 assert abs(m0[0]-L0)<1e-6
 out=dict(reference=[ref[0].tolist(),ref[1]],heldout='known true-relaxed chart; heldout potential/hessian target; common hard-center affine anchor from seed GP')
 for mode in ['exact','diag','linear','soft']:
  g,seen=clone(acc);rows=[outcome(g,A,b,const,ref,[],None)]
  for it in range(3):
   pts,sel,diag=select(g,A,b,const,seen,mode,2.,it==0)
   g.collect_true(pts);g.model.set_length_scale(g.model.length_scale);g.fits+=1;seen.extend(pts)
   rows.append(outcome(g,A,b,const,ref,sel,diag))
   print(mode,g.gradient,rows[-1]['nneg'],rows[-1]['disks'],sel,flush=True)
  out[mode]=rows;json.dump(out,open('disk-acquire.json','w'),indent=2)
