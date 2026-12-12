"""Symmetry-reduced raw CBE probe acquisition; no held-out modes in the policy."""
from gatecurv_soft import *
from symmetry import cyclic,mirror
from scipy.special import ndtr
_,tr,per,R=cyclic()[0]
_,pm,RM=mirror(tr,per,R)
def repr_mat(p,r):
 X=np.eye(d).reshape(6,3,d)[p]
 return np.einsum('ijk,jl->ilk',X,r).reshape(d,d)
G=repr_mat(per,R);J=repr_mat(pm,RM)
group=[np.linalg.matrix_power(G,k) for k in range(3)]+[J@np.linalg.matrix_power(G,k) for k in range(3)]
BB=B.reshape(N*d,-1)
T=BB.T@np.einsum('ij,njk->nik',G,B).reshape(N*d,-1)
P=(2*np.eye(len(T))-T-T@T)/3
P=P@((np.eye(len(T))+BB.T@B[(-np.arange(N))%N].reshape(N*d,-1))/2)
w,ve=eigh((P+P.T)/2,check_finite=False)
epar=ve[:,w>.5]
rot=np.einsum('ndb,bk->ndk',B,epar,optimize=True)
r2=np.load('soft-basis.npz')['v'][:,:,1:].reshape(N*d,2)
def project_h(h):return sum(U@h@U.T for U in group)/6
def state(g):
 e,gr,hs=g.mean_pes(x,2);h=project_h(ward.ward(gr,massh(hs)))
 H=matrix(h)
 L,Z=eigh(epar.T@H@epar,subset_by_index=[0,1],check_finite=False)
 V=np.einsum('ndb,bk->ndk',rot,Z,optimize=True)
 return e,h,H,L,V

def goal(g,V):
 # A_E=(1/2) sum of the two outer products, so it is invariant to basis choice.
 A=.5*dt*np.einsum('nik,njk->nij',V,V)[None]
 A,b=ward_fun(A);c=np.zeros(A.shape[:2]);m=g.model;ell=m.length_scale;w=g.to_z(x)/ell;A/=ell**2;b/=ell
 Ch=np.tril(m._chol)
 L=solve_triangular(Ch,fun_cross(w,m._w,A,b,c).T,lower=True,check_finite=False)
 var=float(m.sigma2*(fun_self(w,A,b,c)-L.T@L).item())
 return A,b,c,w,L,var
def choose(g,V,seen,step,mode):
 A,b,c,w,U,var=goal(g,V)
 C=[];q=[]
 h=.35
 if mode=='variance':
  # Same directions and procedure; only the block criterion differs.
  pass
 for i in np.arange(0,33,2):
  vi=V[i]
  wl,e1=eigh(vi@vi.T,subset_by_index=[d-2,d-1])
  for k,v in enumerate(e1.T):
   pts=np.array([x[i]+h*v/M,x[i]-h*v/M])
   if min(np.linalg.norm(pts[:,None]-np.array(seen)[None],axis=-1).ravel(),default=1.)<1e-8:continue
   C.append(pts);q.append((i,k))
 C=np.stack(C);zz=g.to_z(C.reshape(-1,d))/g.model.length_scale;chol=np.tril(g.model._chol)
 L=solve_triangular(chol,cross(zz,g.model._w).T,lower=True,check_finite=False)
 Z=fun_cross(w,zz,A,b,c)-U.T@L
 K=cross(zz,zz)-L.T@L;K.flat[::len(K)+1]+=g.model.jitter
 keep=np.arange(len(K)).reshape(len(C),-1);res=[];picked=[]
 for _ in range(step//2):
  sel=-1;score=-1;chosen=None
  for i,ix in enumerate(keep):
   if i in res:continue
   S=K[np.ix_(ix,ix)];F=cholesky(S,lower=True,check_finite=False)
   if mode=='variance':
    gg=np.flatnonzero(ix%(d+1));tmp=float(np.trace(S[gg[:,None],gg]))
   else:tmp=float(np.linalg.norm(solve_triangular(F,Z[:,ix].T,lower=True))**2)
   if tmp>score:sel,score,chosen=i,tmp,F
  ix=keep[sel];res.append(sel);picked.append([int(q[sel][0]),q[sel][1],score])
  R=solve_triangular(chosen,K[ix],lower=True,check_finite=False);K-=R.T@R
  Z-=solve_triangular(chosen,Z[:,ix].T,lower=True,check_finite=False).T@R
 return np.vstack(C[res]),picked

def run(mode):
 g=new(seed);seen=list(x[seed]);picked=None;obs=[]
 for i in range(9):
  e,h,H,L,V=state(g)
  lam=eigh(H,eigvals_only=True,check_finite=False)
  var=goal(g,V)[-1]
  ov=float(np.linalg.norm(V.reshape(N*d,2).T@r2,'fro')**2/2)
  record=dict(calls=g.gradient,nneg=int(sum(lam<0)),Emean=float(np.mean(L)),Esplit=float(np.ptp(L)),Estd=float(np.sqrt(var)),E_overlap=ov,soft_bad=float(ndtr(-np.mean(L)/np.sqrt(var))),log_error=float(-.5*np.log(abs(lam)).sum()-dt*e.sum()-truth),last=picked)
  print(mode,record,flush=True);obs.append(record)
  if i==8:break
  pts,picked=choose(g,V,seen,8,mode);g.collect_true(pts);g.model.set_length_scale(g.model.length_scale);g.fits+=1;seen.extend(pts)
 return obs
if __name__=='__main__':
 result={}
 for mode in ('trace','variance'):
  result[mode]=run(mode);json.dump(result,open('irrep-gate.json','w'),indent=2)
