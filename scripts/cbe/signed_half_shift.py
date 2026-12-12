"""CBE half-time-shift blind spot: no GP fit or new path optimization."""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
import scipy.linalg as la
from scipy.integrate import quad

PARSER=argparse.ArgumentParser()
PARSER.add_argument('paths',nargs='+',type=Path)
PARSER.add_argument('--oracle',type=Path,required=True)
PARSER.add_argument('--lib',type=Path,required=True)
PARSER.add_argument('--static',type=Path)
PARSER.add_argument('--step',type=float,default=1e-5)
PARSER.add_argument('--output',type=Path,required=True)
args=PARSER.parse_args()
spec=importlib.util.spec_from_file_location('pes_cbe',args.oracle)
p=importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
p.HERE=args.lib.resolve().parent
MW=np.sqrt(p.MASSES); kb=3.1668152e-6
SCALE=(.03812*.52918)/.0201723

def half_shift(q,T):
 n,d=q.shape; m=n//2; dt=1/(kb*T*n)
 H0=SCALE*p.hessians(q/MW,step=args.step)/MW[:,None]/MW[None,:]*dt
 he=(H0[:m]+H0[m:])/2; ho=(H0[:m]-H0[m:])/2
 r=q.mean(axis=0).reshape(-1,3)
 R=np.column_stack([np.tile(np.eye(3)[i],d//3)*MW for i in range(3)]+
       [np.cross(np.eye(3)[i],r).ravel() for i in range(3)])
 Ue=la.null_space(np.tile(R,(m,1)).T)
 a=2*np.pi*np.arange(n)/n; e=np.cos(a)@q; amp=2*la.norm(e)/n; e/=la.norm(e)
 Uo=la.null_space(np.column_stack([(np.cos(a[:m])[:,None]*e).ravel(),
                                     (np.sin(a[:m])[:,None]*e).ravel()]).T)
 K=2*np.eye(m)-np.eye(m,k=1)-np.eye(m,k=-1)
 K[0,-1]=K[-1,0]=-1
 KPe=np.kron(K,np.eye(d))/dt
 Ke=KPe+la.block_diag(*he)
 K[0,-1]=K[-1,0]=1
 KPo=np.kron(K,np.eye(d))/dt
 Ko=KPo+la.block_diag(*he)
 A=Ue.T@Ke@Ue; D=Uo.T@Ko@Uo; B=Ue.T@la.block_diag(*ho)@Uo
 ae,Ua=la.eigh(A); de,Ud=la.eigh(D)
 full=np.block([[A,B],[B.T,D]])
 fe=la.eigvalsh(full)
 assert ae[0]<0<ae[1] and de[0]>0 and fe[0]<0<fe[1], [ae[:3],de[:3],fe[:3]]
 W=(Ua.T@B@Ud)/np.sqrt(abs(ae)[:,None]*de[None,:])
 X=W.T@(np.sign(ae)[:,None]*W); X=(X+X.T)/2
 lam=la.eigvalsh(X)
 assert lam[-1]<1
 y=-.5*np.log1p(-lam).sum(); q2=.5*np.trace(X)
 ref=-.5*(np.log(abs(fe)).sum()-np.log(abs(ae)).sum()-np.log(de).sum())
 # Monotone deterministic bounds on omitted logdet orders. The cubic bound is
 # not valid for arbitrary eigenvalues; here we use the exact integral bound.
 asum=(lam**2).sum()
 rlo=asum/(4*(1+max(0.,-lam[0])))
 rhi=asum/(4*(1-max(0.,lam[-1])))
 dB=la.cho_factor(D); a2=A-B@la.cho_solve(dB,B.T); cd=la.eigvalsh(a2)
 reff=-.5*(np.log(abs(cd)).sum()-np.log(abs(ae)).sum())
 # Deterministic decomposition into effects of the positive and negative rows.
 xp=W[1:].T@W[1:]; P=np.eye(len(X))-xp
 piv=la.eigvalsh(P,subset_by_index=(0,0))[0]
 sparts=None
 if piv>0:
  L=la.cholesky(P,lower=True)
  wn=la.solve_triangular(L,W[0],lower=True)
  sparts=[float(-np.log(np.diag(L)).sum()),float(-.5*np.log1p(wn@wn))]
 # Expansion using independent direct signed-eigenvalue references at several t.
 sequence=[]
 for t in [0.,.25,.5,.75,1.]:
  L=la.eigvalsh(A-t*t*(A-a2))
  reference=-.5*(np.log(abs(L)).sum()-np.log(abs(ae)).sum())
  sequence.append([t,float(reference),float(.5*t*t*np.trace(X)),
                    float(-.5*np.log1p(-t*t*lam).sum())])
 # Recover odd cosine response from two or four physical bead Hessians, with
 # the exact even blocks held fixed. Distinct pilot phases are analytic
 # cosine interpolation nodes, not optimized against the reference.
 sparse_odd=[]
 for ix,freq in [([0],[1]),([0,n//8],[1,3]),([0,n//16,n//8,3*n//16],[1,3,5,7])]:
  weights=np.cos(a[:m,None]*np.array(freq)[None,:])
  fit=la.solve(weights[ix,:],ho[ix,:,:].reshape(len(ix),-1))
  hp=(weights@fit).reshape(m,d,d)
  Z=(Ua.T@(Ue.T@la.block_diag(*hp)@Uo)@Ud)/np.sqrt(abs(ae)[:,None]*de[None,:])
  Xp=Z.T@(np.sign(ae)[:,None]*Z); Xp=(Xp+Xp.T)/2
  laa=la.eigvalsh(Xp)
  if laa[-1]>=1: raise RuntimeError('lost index on sparse odd trace')
  yy=-.5*np.log1p(-laa).sum()
  sparse_odd.append(dict(paired_samples=ix,harmonics=freq,odd_H_calls=2*len(ix),
   error_log=float(yy-y),relative_prefactor_error=float(np.expm1(yy-y)),
   fraction_odd_error=float(abs(yy-y)/abs(y)), log_correction=float(yy)))
 full_sparse=[]
 for k in (2,4,8,16):
  ix=np.arange(k+1)*m//k; weights=np.cos(a[:,None]*np.arange(k+1)[None,:])
  coeff=la.solve(weights[ix,:],H0[ix,:,:].reshape(k+1,-1))
  Hp=(weights@coeff).reshape(n,d,d)
  Hep=(Hp[:m]+Hp[m:])/2; Hop=(Hp[:m]-Hp[m:])/2
  S=la.block_diag(*Hep)
  Anew=Ue.T@(KPe+S)@Ue; Dnew=Uo.T@(KPo+S)@Uo
  Bnew=Ue.T@la.block_diag(*Hop)@Uo
  apr=la.eigvalsh(np.block([[Anew,Bnew],[Bnew.T,Dnew]]))
  ratio=-.5*(np.log(abs(apr)).sum()-np.log(abs(fe)).sum())
  full_sparse.append(dict(samples=len(ix),oracle_gradient_count=len(ix)*2*d,
         negatives=int(sum(apr<0)),relative_prefactor_error=float(np.expm1(ratio)),
         max_H_error=float(np.max(abs(Hp-H0))/dt)))
 endpoint=None
 if args.static:
  qts=np.load(args.static)['q']
  es=[]
  for h in (.5,.25):
   zz=np.array([qts,qts+h*e,qts-h*e])
   hts=SCALE*p.hessians(zz/MW,step=args.step)/MW[:,None]/MW[None,:]*dt
   A0=Ue.T@(KPe+np.kron(np.eye(m),hts[0]))@Ue
   D0=Uo.T@(KPo+np.kron(np.eye(m),hts[0]))@Uo
   B1=Ue.T@np.kron(np.diag(np.cos(a[:m])),(hts[1]-hts[2])/(2*h))@Uo
   ai=la.solve(A0,B1,assume_a='sym')
   ds=la.solve(D0,B1.T,assume_a='pos')
   es.append(float(.5*np.sum(ds.T*ai)))
  endpoint=dict(amplitude=float(amp),coeff=es,reported_q2_per_s=float(q2/(amp*amp)),
    approximate_log=float(amp*amp*es[-1]),same_T_static_comparator=True)
 return dict(temperature=T,n=n,oracle_gradient_count=2*d*n,odd_hess_max=float(np.max(abs(ho))/dt),
  even_low=ae[:3].tolist(),odd_low=de[:3].tolist(),full_low=fe[:3].tolist(),
  max_eigen=float(lam[-1]),min_eigen=float(lam[0]),linear=0.,quadratic=float(q2),
  signed_schur=float(y),direct=float(ref),schur_opposite=float(reff),
  envelope=[float(q2+rlo),float(q2+rhi)],det_positive_and_negative_log_parts=sparts,
  phase_pair_removed=True,points=sequence,sparse_odd=sparse_odd,full_sparse=full_sparse,endpoint=endpoint)

outputs=[]
for path in args.paths:
 t=int(path.name.split('-')[0][3:])
 z=half_shift(np.load(path)['q'],t)
 print(json.dumps(z),flush=True);outputs.append(z)
args.output.write_text(json.dumps(outputs,indent=2)+'\n')
