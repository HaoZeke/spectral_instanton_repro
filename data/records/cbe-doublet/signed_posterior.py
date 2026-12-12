"""Diagnostic posterior in the physically identified C3v signed basis.
Exact Gate covariance contractions before/after symmetry projection.
The held-out eigenbasis is diagnosis-only. The acquisition remains unchanged.
"""
from gatecurv_soft import *
from symmetry import K as K_ring
from scipy.stats import norm
from scipy.linalg import eigvalsh
from scipy.special import ndtr
U0=np.load('soft-basis.npz')['v']
i,j=np.triu_indices(3)
A=dt*np.einsum('nia,nja->anij',U0[:,:,i],U0[:,:,j],optimize=True)
A=(A+A.transpose(0,1,3,2))/2
AA,b=ward_fun(A);c=np.zeros(AA.shape[:2])
labels=['negative','negative-E1','negative-E2','E11','E12','E22']
T=np.zeros((6,6));T[0,0]=1;T[3,3]=T[3,5]=T[5,3]=T[5,5]=.5
S=np.array([[1,0,0,0,0,0],[0,0,0,.5,0,.5]])
def stats(g):
 m=g.model;ell=m.length_scale;w=g.to_z(x)/ell
 co=fun_cross(w,m._w,AA/ell**2,b/ell,c)
 U=solve_triangular(np.tril(m._chol),co.T,lower=True,check_finite=False)
 C=m.sigma2*(fun_self(w,AA/ell**2,b/ell,c)-U.T@U);C=(C+C.T)/2
 dh=ward.ward(g.mean_pes(x,2)[1],massh(g.mean_pes(x,2)[2]))
 vals=dt*np.einsum('nia,nij,nja->a',U0[:,:,i],dh,U0[:,:,j])
 vals+=dt*np.sum(U0[:,:,i]*(K_ring@U0.reshape(N,-1)).reshape(U0.shape)[:,:,j],axis=(0,1))
 Cs=S@C@S.T;cs=np.sqrt(np.diag(Cs));vs=S@vals
 # Exact branch a>0, lambda>0: bivariate Gaussian in [-negative, soft].
 # SciPy's 2D CDF evaluation is a numerical probability, not a physical calibration.
 from scipy.stats import multivariate_normal
 neg=float(ndtr(vs[0]/cs[0]));soft=float(ndtr(-vs[1]/cs[1]))
 joint=float(multivariate_normal.cdf([0.,0.],mean=[-vs[0],vs[1]],cov=np.diag([-1,1])@Cs@np.diag([-1,1]),rng=np.random.default_rng(42)))
 out=dict(calls=g.gradient,raw_mean=vals.tolist(),raw_std=np.sqrt(np.maximum(np.diag(C),0)).tolist(),covariance=C.tolist(),averaged_cov_rank=int(np.linalg.matrix_rank(T@C@T.T)),averaged_signed=vs.tolist(),averaged_std=cs.tolist(),prob_bad_negative=neg,prob_bad_soft=soft,prob_wrong_principal_branch=neg+soft-joint)
 return out
if __name__=='__main__':
 g=new(seed);used=list(x[seed]);rows=[]
 for t in range(9):
  s=stats(g);rows.append(s);print(s,flush=True)
  if t==8:break
  pts,details=batch(g,'ward-soft-fixed',8,used);g.collect_true(pts);g.model.set_length_scale(g.model.length_scale);g.fits+=1;used.extend(pts)
 json.dump(rows,open('signed-posterior.json','w'),indent=2)
