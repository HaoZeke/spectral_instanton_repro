"""Frozen CBE orbit, untouched archived Gate, raw paired E/F curvature preflight."""
from gatepilot import *
from gatepilot import _joint_unit
from scipy.linalg import solve_triangular, cholesky
import json,time
import ward
from scipy.linalg import eigvalsh

def cross(x,y):
 d=x.shape[1];r=x[:,None,:]-y[None,:,:];k=np.exp(-.5*np.einsum('ijd,ijd->ij',r,r))
 C=np.zeros((len(x),d+1,len(y),d+1))
 C[:,0,:,0]=k;C[:,0,:,1:]=k[:,:,None]*r;C[:,1:,:,0]=(-k[:,:,None]*r).transpose(0,2,1)
 base=k[:,:,None,None]*(np.eye(d)-r[:,:,:,None]*r[:,:,None,:])
 C[:,1:,:,1:]=base.transpose(0,2,1,3)
 return C.reshape(len(x)*(d+1),len(y)*(d+1))

def fun_stats(w,y,A,b,c):
 r=w[:,None,:]-y[None,:,:];k=np.exp(-.5*np.einsum('ijd,ijd->ij',r,r))
 ar=np.einsum('tiab,ijb->tija',A,r,optimize=True)
 P=np.einsum('tija,ija->tij',ar,r)-np.trace(A,axis1=-1,axis2=-2)[:,:,None]
 P+=c[:,:,None]-np.einsum('tia,ija->tij',b,r)
 return k,r,P,2*ar-b[:,:,None,:]

def fun_cross(w,y,A,b=None,c=None):
 if b is None:b=np.zeros(A.shape[:3])
 if c is None:c=np.zeros(A.shape[:2])
 k,r,P,G=fun_stats(w,y,A,b,c)
 u=np.einsum('ij,tij->tj',k,P)
 v=np.einsum('ij,tij,ija->tja',k,P,r,optimize=True)-np.einsum('ij,tija->tja',k,G,optimize=True)
 return np.concatenate([u[:,:,None],v],axis=2).reshape(len(A),-1)

def fun_self(w,A,b,c):
 k,r,P,G=fun_stats(w,w,A,b,c)
 K=fun_cross(w,w,A,b,c)@np.concatenate([c[:,:,None],b],axis=2).reshape(len(A),-1).T
 for s in range(len(A)):
  ar=np.einsum('jab,ijb->ija',A[s],r,optimize=True)
  p=np.einsum('ija,ija->ij',ar,r)-np.trace(A[s],axis1=-1,axis2=-2)[None,:]
  con=np.einsum('tiab,jab->tij',A,A[s],optimize=True)
  K[:,s]+=np.einsum('ij,tij->t',k,P*p-2*np.einsum('ija,tija->tij',ar,G)+2*con)
 return (K+K.T)/2

def ward_fun(A):
 AA=[];bb=[]
 for i,(Q,R,P) in enumerate(ward.R):
  X=A[:,i];AA.append(P@X@P)
  # Linear map for each gradient channel (derivatives in mass-weighted z).
  u=np.einsum('kij,jd->ikd',ward.Om,P)
  Y=np.einsum('ikd,kl->ild',u,np.linalg.inv(R))
  XQ=X@Q
  d1=2*np.einsum('tid,ide->te',XQ,Y)
  C=np.einsum('ij,ike->jke',Q,Y)
  d2=np.einsum('tij,ije->te',Q.T@XQ,C)
  bb.append(d1-d2)
 return np.stack(AA,axis=1),np.stack(bb,axis=1)

def emlog(S,a,J):
 K=np.eye(len(S))-S@J
 s,l=np.linalg.slogdet(K)
 if s<=0:raise ValueError('moment not finite')
 return -.5*l+.5*a@np.linalg.solve(K,S@a)

assert np.max(abs(cross(x[:3],x[:3])-_joint_unit(x[:3])))<1e-14

def form(gate,wr=False):
 _,g,h=gate.mean_pes(x,2);h=massh(h); H=matrix(ward.ward(g,h) if wr else h);lam,V=eigh(H,check_finite=False)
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
 ee,gg,hh=gate.mean_pes(x,2)
 hp=massh(hh);H=matrix(hp);l=eigh(H,eigvals_only=True)
 nneg=int(np.count_nonzero(l<0))
 logpart=float(-.5*np.log(abs(l)).sum()-dt*ee.sum())
 hw=ward.ward(gg,hp);lw=eigh(matrix(hw),eigvals_only=True)
 lwerr=float(-.5*np.log(abs(lw)).sum()-dt*ee.sum()-truth)
 # Mode overlap checks whether index agreement is achieved for the physical unstable mode.
 _,v0=eigh(H,subset_by_index=[0,0]);_,vr=eigh(Href,subset_by_index=[0,0]);_,vw=eigh(matrix(hw),subset_by_index=[0,0])
 return dict(ward_overlap=float(abs(vw.T@vr).item()),ward_neg=int(sum(lw<0)),ward_log_error=lwerr,mode_overlap=float(abs(v0.T@vr).item()),calls=gate.gradient, fits=gate.fits,nneg=nneg,eigenvalues=l[:7].tolist(),hessian_rel=float(np.linalg.norm(hp-hr)/np.linalg.norm(hr)),log_error=float(logpart-truth),rate_eligible=nneg==1, last=chosen)

def batch(gate,kind,budget,used):
 wr=kind.startswith('ward')
 H,l,V=form(gate,wr)
 bad=np.arange(1,np.count_nonzero(l<0))
 valid=np.count_nonzero(l<0)==1
 nonlinear=kind.startswith('ward-soft') and valid
 israte=kind in ('rate','ward-linear','ward-rate') or kind.startswith('ward-soft')
 if len(bad)==0:bad=np.argsort(np.abs(l))[:6]
 if israte and valid:
  A=(-.5*dt*np.einsum('nit,njt,t->nij',V,V,1/l,optimize=True))[None]
  c=-dt*np.ones((1,N))
  if nonlinear:
   # Two closest stable modes. Include full symmetric block, not diagonal-only.
   v=V[:,:,1:3]/np.sqrt(l[1:3])[None,None,:]
   S0=dt*np.einsum('ni,nj->nij',v[:,:,0],v[:,:,0]);S1=dt*np.einsum('ni,nj->nij',v[:,:,1],v[:,:,1])
   S01=.5*dt*(np.einsum('ni,nj->nij',v[:,:,0],v[:,:,1])+np.einsum('ni,nj->nij',v[:,:,1],v[:,:,0]))
   A=np.concatenate([A,np.array([S0,S01,S1])]);c=np.concatenate([c,np.zeros((3,N))])
 else:
  W=V[:,:,bad]
  if kind=='goal-total' or israte:W=W/np.sqrt(np.abs(l[bad]))[None,None,:]
  if israte:
   jj,kk=np.triu_indices(len(bad)); WW=dt*np.einsum('nit,njt->tnij',W[:,:,jj],W[:,:,kk],optimize=True)
   A=.5*(WW+WW.transpose(0,1,3,2))*np.where(jj==kk,1,np.sqrt(2))[:,None,None,None]
  else:
   A=dt*np.einsum('nit,njt->tnij',W,W,optimize=True)
  c=np.zeros(A.shape[:2])
 if wr:A,b=ward_fun(A)
 else:b=np.zeros(A.shape[:3])
 ell=gate.model.length_scale; w=gate.to_z(x)/ell; A/=ell**2;b/=ell
 pts=[];loc=[]
 for i in np.arange(0,33,2):
  if kind=='axis':
   dirs=evecS[:,:4].T
  else:
   local=V[i][:,bad]; mat=((A[:,i]@A[:,i]).sum(axis=0)) if israte and valid else local@local.T
   evals,dirs0=eigh(mat);dirs=dirs0[:,-4:].T
  for k,v in enumerate(dirs):
   g=np.array([x[i]+h*v/M,x[i]-h*v/M])
   if min(np.linalg.norm(g[:,None]-np.array(used)[None],axis=-1).ravel(),default=1.)<1e-8:continue
   pts.append(g);loc.append([int(i),int(k)])
 if not pts:return [],[]
 pts=np.stack(pts); zz=gate.to_z(pts.reshape(-1,d))/ell
 a=cross(zz,gate.model._w);tc=fun_cross(w,gate.model._w,A,b,c)
 lo=np.tril(gate.model._chol)
 L=solve_triangular(lo,a.T,lower=True,check_finite=False)
 Lt=solve_triangular(lo,tc.T,lower=True,check_finite=False)
 C=fun_cross(w,zz,A,b,c)-Lt.T@L
 K=cross(zz,zz)-L.T@L
 X0=np.zeros((len(A),len(A))); Sigma=None;moment_rho=None
 if nonlinear:
  Sigma=gate.model.sigma2*(fun_self(w,A,b,c)-Lt.T@Lt)
  Sigma=(Sigma+Sigma.T)/2
  J=np.diag([0,.5,1,.5]);delta=np.array([1.,0,0,0])
  r0=eigvalsh(Sigma)
  moment_rho=float(eigvalsh(2*np.sqrt(J)@Sigma@np.sqrt(J))[-1])
  if min(r0)<-1e-10 or moment_rho>=1:nonlinear=False
 K.flat[::len(K)+1]+=gate.model.jitter
 keep=np.arange(len(K)).reshape(len(pts),-1);chosen=[];picks=[]
 for it in range(budget//2):
  best=-np.inf;itake=-1;Tbest=None
  for j,ix in enumerate(keep):
   if j in chosen:continue
   S=K[np.ix_(ix,ix)]; Ch=cholesky(S,lower=True,check_finite=False)
   if kind=='axis' or kind.startswith('ward-soft-variance'):
    gsel=np.where(ix%(d+1)!=0)[0];val=float(np.trace(S[gsel[:,None],gsel]))
   else:
    # Expected sum of squared Rayleigh errors removed by actual raw E/F block.
    Vt=solve_triangular(Ch,C[:,ix].T,lower=True,check_finite=False)
    if kind.startswith('ward-soft-linear'):
     val=float(np.linalg.norm(Vt[:,:1] if valid else Vt)**2)
    elif nonlinear:
     Ca=X0+gate.model.sigma2*(Vt.T@Vt)
     val=emlog(Sigma+Ca,np.sqrt(2)*delta,J)+emlog(Sigma-Ca,delta*0,J)
    else:
     val=float(np.linalg.norm(Vt if Sigma is None else Vt[:,1:])**2)
   if val>best:best=val;itake=j;Tbest=Ch
  if itake<0:break
  j=itake;ix=keep[j];chosen.append(j);picks.append([*loc[j],best,'variance' if kind.startswith('ward-soft-variance') else ('linear-ablation' if kind.startswith('ward-soft-linear') and valid else ('quadratic' if nonlinear else ('soft-block' if Sigma is not None else ('linear' if israte and valid else 'inertia')))),moment_rho])
  R=solve_triangular(Tbest,K[ix],lower=True,check_finite=False)
  K-=R.T@R
  Y=solve_triangular(Tbest,C[:,ix].T,lower=True,check_finite=False)
  X0+=gate.model.sigma2*(Y.T@Y)
  C-=Y.T@R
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
  gate.collect_true(pts)
  if kind.endswith('-fixed'):gate.model.set_length_scale(gate.model.length_scale);gate.fits+=1
  else:gate._fit()
  used.extend(pts)
  row=score_eval(gate,rows,details);rows.append(row)
  print(kind,row,flush=True)
 return rows

if __name__=='__main__':
 t=time.perf_counter()
 out={}
 for kind in sys.argv[1:] or ['force','axis','goal','goal-total']:
  out[kind]=run(kind,64,8)
  out['seconds']=time.perf_counter()-t
  json.dump(out,open('gatecurv-ablations.json','w'),indent=2)
