"""Frozen CBE orbit, untouched archived Gate, raw paired E/F curvature preflight."""
from gatepilot import *
from gatepilot import _joint_unit
from scipy.linalg import solve_triangular, cholesky
import json,time

def cross(x,y):
 d=x.shape[1];r=x[:,None,:]-y[None,:,:];k=np.exp(-.5*np.einsum('ijd,ijd->ij',r,r))
 C=np.zeros((len(x),d+1,len(y),d+1))
 C[:,0,:,0]=k;C[:,0,:,1:]=k[:,:,None]*r;C[:,1:,:,0]=(-k[:,:,None]*r).transpose(0,2,1)
 base=k[:,:,None,None]*(np.eye(d)-r[:,:,:,None]*r[:,:,None,:])
 C[:,1:,:,1:]=base.transpose(0,2,1,3)
 return C.reshape(len(x)*(d+1),len(y)*(d+1))

def fun_cross(w,y,A):
 # Cov(sum_i A[k,i]:Hess_w f(w_i), [f(y), d_w f(y)]).
 r=w[:,None,:]-y[None,:,:]; k=np.exp(-.5*np.einsum('ijd,ijd->ij',r,r))
 ar=np.einsum('tiab,ijb->tija',A,r,optimize=True)
 poly=np.einsum('tija,ija->tij',ar,r)-np.trace(A,axis1=-1,axis2=-2)[:,:,None]
 c=np.einsum('ij,tij->tj',k,poly)
 g=np.einsum('ij,tij,ija->tja',k,poly,r,optimize=True)-2*np.einsum('ij,tija->tja',k,ar,optimize=True)
 return np.concatenate([c[:,:,None],g],axis=2).reshape(len(A),-1)

assert np.max(abs(cross(x[:3],x[:3])-_joint_unit(x[:3])))<1e-14

def form(gate):
 H=matrix(massh(gate.mean_pes(x,2)[2]));lam,V=eigh(H,check_finite=False)
 return H,lam,np.einsum('ndb,bk->ndk',B,V,optimize=True)

evS,evecS=eigh(massh(hs[0]))
# The archived optional probes use the first four saddle modes.
h=.35
seed=np.arange(0,33,4)
# Native Hessian reserve. Use only in evaluation, never in design or in training.
hr=massh(p.evaluate(x,2)[2]); Href=matrix(hr);lref=eigh(Href,eigvals_only=True)
assert np.count_nonzero(lref<0)==1
truth=-.5*np.log(abs(lref)).sum()-dt*p.energies(x).sum()

def score_eval(gate, hist,chosen):
 ee,_,hh=gate.mean_pes(x,2)
 hp=massh(hh);H=matrix(hp);l=eigh(H,eigvals_only=True)
 nneg=int(np.count_nonzero(l<0))
 logpart=float(-.5*np.log(abs(l)).sum()-dt*ee.sum())
 return dict(calls=gate.gradient, fits=gate.fits,nneg=nneg,eigenvalues=l[:7].tolist(),hessian_rel=float(np.linalg.norm(hp-hr)/np.linalg.norm(hr)),log_error=float(logpart-truth),rate_eligible=nneg==1, last=chosen)

def batch(gate,kind,budget,used):
 H,l,V=form(gate)
 # All negative modes except the expected first are defects (not a clipping rule).
 # At valid inertia, move to all closest gaps tied in absolute value (up to 6 diagnostics).
 bad=np.arange(1,np.count_nonzero(l<0))
 if len(bad)==0:bad=np.argsort(np.abs(l))[:6]
 A=dt*np.einsum('nit,njt->tnij',V[:,:,bad],V[:,:,bad],optimize=True)
 # Unit Frobenius mass removes arbitrary across-mode weights; signs still checked on full projected H.
 if kind=='goal-total':
  A=A/np.maximum(np.abs(l[bad]),np.finfo(float).tiny)[:,None,None,None]
 ell=gate.model.length_scale; w=gate.to_z(x)/ell; A/=ell**2
 pts=[];loc=[]
 for i in np.arange(0,33,2):
  if kind=='axis':
   dirs=evecS[:,:4].T
  else:
   local=V[i][:,bad]; evals,dirs0=eigh(local@local.T);dirs=dirs0[:,-4:].T
  for k,v in enumerate(dirs):
   g=np.array([x[i]+h*v/M,x[i]-h*v/M])
   if min(np.linalg.norm(g[:,None]-np.array(used)[None],axis=-1).ravel(),default=1.)<1e-8:continue
   pts.append(g);loc.append([int(i),int(k)])
 if not pts:return [],[]
 pts=np.stack(pts); zz=gate.to_z(pts.reshape(-1,d))/ell
 a=cross(zz,gate.model._w);tc=fun_cross(w,gate.model._w,A)
 lo=np.tril(gate.model._chol)
 L=solve_triangular(lo,a.T,lower=True,check_finite=False)
 Lt=solve_triangular(lo,tc.T,lower=True,check_finite=False)
 C=fun_cross(w,zz,A)-Lt.T@L
 K=cross(zz,zz)-L.T@L
 K.flat[::len(K)+1]+=gate.model.jitter
 keep=np.arange(len(K)).reshape(len(pts),-1);chosen=[];picks=[]
 for it in range(budget//2):
  best=-np.inf;itake=-1;Tbest=None
  for j,ix in enumerate(keep):
   if j in chosen:continue
   S=K[np.ix_(ix,ix)]; Ch=cholesky(S,lower=True,check_finite=False)
   if kind=='axis':
    gsel=np.where(ix%(d+1)!=0)[0];val=float(np.trace(S[gsel[:,None],gsel]))
   else:
    # Expected sum of squared Rayleigh errors removed by actual raw E/F block.
    val=float(np.linalg.norm(solve_triangular(Ch,C[:,ix].T,lower=True,check_finite=False))**2)
   if val>best:best=val;itake=j;Tbest=Ch
  if itake<0:break
  j=itake;ix=keep[j];chosen.append(j);picks.append([*loc[j],best])
  R=solve_triangular(Tbest,K[ix],lower=True,check_finite=False)
  K-=R.T@R
  C-=solve_triangular(Tbest,C[:,ix].T,lower=True,check_finite=False).T@R
 return np.vstack(pts[chosen]),picks

def run(kind,budget,step):
 gate=new(seed);used=list(x[seed]);rows=[score_eval(gate,[],[])]
 for j in range(0,budget,step):
  if kind=='force':
   todo=[i for i in range(33) if not any(np.linalg.norm(x[i]-y)<1e-8 for y in used)]
   if len(todo)<step:break
   ix=np.asarray(todo); _,_,_,std,_=gate._from_model(x[ix],1)
   idx=ix[np.argsort(-std,kind='stable')[:step]]
   pts=x[idx];details=idx.tolist()
  else:
   pts,details=batch(gate,kind,step,used)
   if not len(pts):break
  gate.collect_true(pts);gate._fit();used.extend(pts)
  row=score_eval(gate,rows,details);rows.append(row)
  print(kind,row,flush=True)
 return rows

if __name__=='__main__':
 t=time.perf_counter()
 out={}
 for kind in sys.argv[1:] or ['force','axis','goal','goal-total']:
  out[kind]=run(kind,64,8)
  out['seconds']=time.perf_counter()-t
  json.dump(out,open('gatecurv.json','w'),indent=2)
