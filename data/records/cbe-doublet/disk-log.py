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
from scipy.stats import qmc
from scipy.special import ndtri

DG=np.load('disk-pwl-geometry.npz'); qd=DG['q'];s=DG['s'];t=DG['t'];F=DG['F'];kin=DG['kin']
kHard=dt*F.T@(K_ring@F.reshape(N,-1)).reshape(N*d,-1)
Fn=F.reshape(N,d,-1)
ZZ=qd.reshape(-1,d)/M
# Latent L, and 16 deterministic chart soft actions relative to center.
W=np.zeros((len(s),len(s)));W[0,0]=-1
W[1:,1:]=np.eye(len(s)-1)
W[1:,0]=-1
Wbig=np.repeat(dt*W,N,axis=1)
assert len(s)==17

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
 const=np.r_[-.5*np.log(abs(e)).sum()+.5*len(e)-.5*np.sum((V/e[None,:])*(kHard@V)),np.zeros(len(s)-1)]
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
 from scipy.spatial.distance import cdist
 return np.exp(-.5*cdist(v,w,metric='sqeuclidean'))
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
def rule(rad,n=8,nang=10):
 t,w=leggauss(n);v,z=leggauss(nang)
 sr=np.arange(0,4.01,.5)**2
 θ=(v+1)*np.pi/6
 F=[];L=[]
 # Integrate each known chart panel; ds*s=du/2 with u=s^2,
 # and angular C3v symmetry directly encoded in convex weights.
 for j in range(len(sr)-1):
  a,b=sr[j],min(rad*rad,sr[j+1])
  if b<=a:break
  u=(a+b)/2+(b-a)*t/2
  p=(u-a)/(sr[j+1]-a);v=(1+np.cos(3*θ))/2
  f=np.zeros((n,nang,len(s)));f[:,:,0]=1
  if j>0:
   f[:,:,j]=-(1-p[:,None])*v;f[:,:,8+j]=-(1-p[:,None])*(1-v)
  f[:,:,j+1]=-p[:,None]*v;f[:,:,j+9]=-p[:,None]*(1-v)
  logs=np.log(w[:,None]*z[None,:]*(b-a)/8)
  F.append(f.reshape(-1,len(s)));L.append(logs.ravel())
 return np.vstack(F),np.concatenate(L)
def risk(mu,Σ,C,rad):
 f,logs=rule(rad)
 a=logs+f@mu+.5*np.sum((f@Σ)*f,axis=1)
 return logsumexp(a[:,None]+a[None,:]+f@C@f.T)
def means(mu,Σ,rad):
 f,logs=rule(rad)
 out=logs+f@mu
 return float(logsumexp(out)),float(logsumexp(out+.5*np.sum((f@Σ)*f,axis=1)))
def candidates(g,A,seen):
 pairs=[];desc=[]
 _,_,V=form(g,True)
 for i in np.arange(0,33,4):
  for j in [1,2]:
   v=V[i,:,j];v/=np.linalg.norm(v)
   pairs.append(np.array([x[i]+.35*v/M,x[i]-.35*v/M]));desc.append(['local',int(i),j])
  _,Vh=eigh(-A[0,i],subset_by_index=[d-2,d-1],check_finite=False)
  for j,v in enumerate(Vh.T):
   pairs.append(np.array([x[i]+.35*v/M,x[i]-.35*v/M]));desc.append(['hard',int(i),j])
  for a in [1,2,4,8]:
   pairs.append(qd[[a,a+8],i]/M);desc.append(['disk',int(i),a])
 result=[];D=[]
 for pp,m in zip(pairs,desc):
  if np.linalg.norm(pp[0]-pp[1])<1e-9:continue
  if min(np.linalg.norm(pp[:,None]-np.array(seen)[None,:,:],axis=-1).ravel(),default=1.)<1e-9:continue
  if any(np.linalg.norm(pp0-pp)<1e-9 or np.linalg.norm(pp0-pp[::-1])<1e-9 for pp0 in result):continue
  result.append(pp);D.append(m)
 return np.array(result),D
def typical_features(mu,S,f,logs,m):
 # Fixed Sobol order with a fixed scramble; compare two nested resolutions.
 # This approximates a Gaussian expectation, not an interval certificate.
 u=qmc.Sobol(len(mu),scramble=True,seed=20261211).random_base2(m)
 z,V=eigh(S);events=mu+ndtri(u)@(V*np.sqrt(np.maximum(z,0))).T
 v=logs[:,None]+f@events.T
 w=np.exp(v-logsumexp(v,axis=0)[None,:])
 ell=w.T@f
 return ell.mean(0),ell.T@ell/len(ell)

def select(g,A,b,const,seen,mode,rad,report):
 pts,desc=candidates(g,A,seen);mu,S,Q,K,_=props(g,A,b,const,pts.reshape(-1,d))
 # n=24×10 product quadrature. Compute each matrix product via rank <=4.
 f,logs=rule(rad)
 a=logs+f@mu+.5*np.sum((f@S)*f,axis=1)
 A0=a[:,None]+a[None,:]
 p=np.exp(a-logsumexp(a));linear=p@f
 l1,M=typical_features(mu,S,f,logs,9);l2,M2=typical_features(mu,S,f,logs,10)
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
   elif mode=='log-first':v=l2@dC@l2
   elif mode=='log-upper':v=np.sum(M2*dC)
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
  return pts[idx].reshape(-1,d),picked,[mu.tolist(),S.tolist(),sc0,raw0,raw1,{'qmc_first_refinement':float(np.linalg.norm(l2-l1)), 'qmc_upper_refinement':float(np.linalg.norm(M2-M))}]
 return pts[idx].reshape(-1,d),picked,None

def reference():
 from scipy.integrate import simpson
 from continue_doublet import ldlval
 true_e=dt*p.energies(ZZ).reshape(len(qd),N).sum(1)
 H=hard_matrix(massh(p.hessians(x)));n,d=ldlval(H);assert n==1
 arr=np.r_[-d/2,np.zeros(len(s)-1)]+W@(true_e+kin)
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
                    log_soft_fit_bias=float(means(true,np.zeros_like(S),rad)[0]-tr))
 return dict(calls=g.gradient,nneg=n,disks=out,mean=mu.tolist(),covariance=S.tolist(),picks=picks,diagnostic=diagnostic)

if __name__=='__main__':
 g,seen,acc=start(57);A,b,const=hook(g);ref=reference()
 m0=props(g,A,b,const,x[:1])[0]
 H0=hard_matrix(project_h(ward.ward(g.mean_pes(x,2)[1],massh(g.mean_pes(x,2)[2]))));L0=-np.linalg.slogdet(H0)[1]/2-kin[0]-dt*g.mean_pes(x,0)[0].sum()
 print('anchor identity',m0[0]-L0,flush=True)
 assert abs(m0[0]-L0)<1e-6
 out=dict(reference=[ref[0].tolist(),ref[1]],heldout='known true-relaxed chart; heldout potential/hessian target; common hard-center affine anchor from seed GP')
 for mode in ['log-first','log-upper']:
  g,seen=clone(acc);rows=[outcome(g,A,b,const,ref,[],None)]
  for it in range(3):
   pts,sel,diag=select(g,A,b,const,seen,mode,4.,it==0)
   g.collect_true(pts);g.model.set_length_scale(g.model.length_scale);g.fits+=1;seen.extend(pts)
   rows.append(outcome(g,A,b,const,ref,sel,diag))
   print(mode,g.gradient,rows[-1]['nneg'],rows[-1]['disks'],sel,flush=True)
  out[mode]=rows;json.dump(out,open('disk-log.json','w'),indent=2)
