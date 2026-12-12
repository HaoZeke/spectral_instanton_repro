"""Covariant pointwise Hessian repair, with a single collective ring quotient."""
from gatepilot import *
from scipy.linalg import qr,solve_triangular

ma=p.MASSES.reshape(-1,3)[:,0]
r=x.reshape(N,6,3)
rc=r-np.einsum('icd,c->id',r,ma)[:,None,:]/sum(ma)
Trans=np.array([(np.tile(np.eye(3)[i],6)*M) for i in range(3)]).T
T=Trans/np.linalg.norm(Trans,axis=0)
Pt=np.eye(d)-T@T.T
Om=np.array([np.kron(np.eye(6),np.cross(np.eye(3)[i],np.eye(3)).T) for i in range(3)])
R=[]
for i in range(N):
 U0=np.einsum('ijk,k->ji',Om,rc[i].ravel()*M)
 Q,R0=qr(U0,mode='economic')
 R.append((Q,R0,np.eye(d)-T@T.T-Q@Q.T))

def trans(h):return Pt@h@Pt

def ward(grad,h):
 out=[]
 for k,(Q,R0,P) in enumerate(R):
  g=P@(grad[k]/M)
  GW=np.einsum('ijk,k->ji',Om,g)
  Y=solve_triangular(R0.T,GW.T,lower=True).T
  C=Q.T@Y
  # The antisymmetric block is numerical zero for an exactly invariant gradient.
  C=(C+C.T)/2
  out.append(P@h[k]@P+Y@Q.T+Q@Y.T-Q@C@Q.T)
 return np.array(out)
if __name__=='__main__':
 gt=p.evaluate(x,1)[1]
 ht=massh(p.evaluate(x,2)[2]);print('FD target repair',np.linalg.norm(ward(gt,ht)-ht)/np.linalg.norm(ht))
 for ns in [5,9,13,17,25,33]:
  seed=np.unique(np.linspace(0,32,ns).astype(int))
  gate=new(seed);e1,g1,h1=gate.mean_pes(x,2);hh=massh(h1)
  row=[]
  for htest in [hh,trans(hh),ward(g1,hh)]:
   l=eigh(matrix(htest),eigvals_only=True);row.append([int(sum(l<0)),np.linalg.norm(htest-ht)/np.linalg.norm(ht),l[:5].tolist()])
  print(ns,row,flush=True)
