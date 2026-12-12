"""Find CBE orbit's spatial stabilizer and signed fluctuation representations."""
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,null_space
import itertools,sys,os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
base=Path(__file__).resolve().parent
root=base.parent
sys.path.insert(0,os.environ.get('CBE_ORACLE_DIR',str(base.parents[2]/'scripts/si/src')))
import pes_cbe as p
p.HERE=Path(os.environ.get('CBE_LIB_DIR',str(base.parents[2]/'scripts/si/src')))
a=np.load(base/'cbe_chain_slice.npz')
q=a['q']; N,d=q.shape
U=a['U'].reshape(N*d,-1)
B=null_space(U.T).reshape(N,d,N*d-U.shape[1])
M=np.sqrt(p.MASSES); x=q/M
beta=1/(3.1668152e-6*150);dt=beta/N
K=(2*np.eye(N)-np.roll(np.eye(N),1,axis=1)-np.roll(np.eye(N),-1,axis=1))/dt**2
def massh(h):return h/M[:,None]/M[None,:]
def act_h(h,v):return dt*(K@v+np.einsum('ijk,ik->ij',h,v))
def matrix(h):return dt*(np.einsum('ndb,nm,mdc->bc',B,K,B,optimize=True)+np.einsum('ndb,ndk,nkc->bc',B,h,B,optimize=True))
def xyz(v):return v.reshape(N,6,3)
def cyclic():
 z=xyz(q);ma=p.MASSES.reshape(-1,3)[:,0]
 center=np.einsum('ijk,j->ik',xyz(x),ma)/sum(ma)
 z=z-center[:,None,:]*M.reshape(6,3)
 z0=z.reshape(-1,3)
 rows=[]
 # Test all nontrivial cycles of three equivalent hydrogen atoms.
 for tr in itertools.combinations([0,2,3,4,5],3):
  perm=np.arange(6);perm[list(tr)]=np.roll(tr,1)
  t=z[:,perm].reshape(-1,3);v,s,wh=np.linalg.svd(t.T@z0);D=np.diag([1.,1.,np.sign(np.linalg.det(v@wh))]);R=v@D@wh
  er=float(np.linalg.norm(t@R-z0)/np.linalg.norm(z0))
  rows.append((er,tr,perm,R))
 rows.sort(key=lambda t:t[0])
 return rows
def apply(v,perm,R):return (xyz(v)[:,perm]@R).reshape(N,d)
def mirror(tr,perm,R):
 z=xyz(q);ma=p.MASSES.reshape(-1,3)[:,0];center=np.einsum('ijk,j->ik',xyz(x),ma)/sum(ma)
 z=z-center[:,None,:]*M.reshape(6,3);z0=z.reshape(-1,3)
 mperm=np.arange(6);mperm[[tr[0],tr[1]]]=[tr[1],tr[0]]
 t=z[:,mperm].reshape(-1,3);v,s,wh=np.linalg.svd(t.T@z0);D=np.diag([1.,1.,-np.sign(np.linalg.det(v@wh))]);R0=v@D@wh
 return float(np.linalg.norm(t@R0-z0)/np.linalg.norm(z0)),mperm,R0
if __name__=='__main__':
 rows=cyclic();er,tr,perm,R=rows[0];print('cycling',[(r,t) for r,t,_,_ in rows],flush=True)
 er0,mp,MR=mirror(tr,perm,R)
 h=massh(p.evaluate(x,2)[2]); H=matrix(h);l,V=eigh(H,check_finite=False)
 pB=(B.reshape(N,6,3,-1)[:,perm]);PB=np.einsum('nijk,jl->nilk',pB,R).reshape(N*d,-1)
 Hrep=B.reshape(N*d,-1).T@PB
 MB=np.einsum('nijk,jl->nilk',B.reshape(N,6,3,-1)[:,mp],MR).reshape(N*d,-1)
 Mrep=B.reshape(N*d,-1).T@MB
 er3=np.linalg.norm(np.linalg.matrix_power(R,3)-np.eye(3));er2=np.linalg.norm(MR@MR-np.eye(3))
 VH=V[:,:5]
 out=dict(cycle_error=er,mirror_error=er0,permutation=perm.tolist(),mirror_permutation=mp.tolist(),R=R.tolist(),MR=MR.tolist(),R3=float(er3),M2=float(er2),orth=float(np.linalg.norm(Hrep.T@Hrep-np.eye(len(Hrep)))),comm=float(np.linalg.norm(H@Hrep-Hrep@H)/np.linalg.norm(H)),comm_mirror=float(np.linalg.norm(H@Mrep-Mrep@H)/np.linalg.norm(H)),mode_symmetry=(VH.T@Hrep@VH).tolist(),mode_reflection=(VH.T@Mrep@VH).tolist(),eigenvalues=l[:8].tolist())
 print(out,flush=True)
 json.dump(out,open('symmetry.json','w'),indent=2)
 np.savez('soft-basis.npz',v=np.einsum('ndb,bk->ndk',B,V[:,:3]),lam=l[:3])
