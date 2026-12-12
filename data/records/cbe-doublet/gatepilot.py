import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,types,glob
import numpy as np
from scipy.linalg import eigh,null_space
cwd=Path(__file__).parent.resolve()
repo=Path(os.environ['GPRIDGE_ARCHIVE_DIR']) if 'GPRIDGE_ARCHIVE_DIR' in os.environ else Path(glob.glob(str(cwd/'gpridge-f7*'))[0]);bench=repo/'bench/instanton_gp'
# Use frozen pure-Python modules without asking the unrelated main package to import its compiled extension.
pkg=types.ModuleType('gpridge');pkg.__path__=[str(repo/'python/gpridge')];sys.modules['gpridge']=pkg
pki=types.ModuleType('gpridge.instanton');pki.__path__=[str(repo/'python/gpridge/instanton')];sys.modules['gpridge.instanton']=pki
from gpridge.instanton.gate import Gate
from gpridge.instanton.manifold_ef import _joint_unit
root=cwd.parent
sys.path.insert(0,os.environ.get('CBE_ORACLE_DIR',str(base.parents[2]/'scripts/si/src')))
import pes_cbe as p
p.HERE=Path(os.environ.get('CBE_LIB_DIR',str(base.parents[2]/'scripts/si/src')))
zdata=np.load(cwd/'cbe_chain_slice.npz')
q=zdata['q']; N,d=q.shape
U=zdata['U'].reshape(N*d,7); B=null_space(U.T).reshape(N,d,N*d-7)
M=np.sqrt(p.MASSES); x=q/M
xs=np.loadtxt(bench/'data/cbe_saddle_x.txt'); e,g,hs=p.evaluate(xs[None],2)
S=(2*np.eye(N)-np.roll(np.eye(N),1,axis=1)-np.roll(np.eye(N),-1,axis=1))
beta=1/(3.1668152e-6*150);dt=beta/N
K=dt*np.einsum('ndb,nm,mdc->bc',B,S/dt**2,B,optimize=True)
def matrix(h):return K+dt*np.einsum('ndb,ndk,nkc->bc',B,h,B,optimize=True)
def new(seed):
 gate=Gate(p.evaluate,xs,e[0],g[0],hs[0],p.MASSES)
 gate.observe_true(x[seed]);return gate
def massh(h):return h/M[:,None]/M[None,:]
if __name__=='__main__':
 for ns in [5,9,13,17,25,33]:
  seed=np.unique(np.linspace(0,32,ns).astype(int))
  gate=new(seed);hh=massh(gate.mean_pes(x,2)[2]); l=eigh(matrix(hh),eigvals_only=True)
  print(ns,gate.model.length_scale,gate.model.sigma2,l[:5],sum(l<0), flush=True)
 hl=massh(p.evaluate(x,2)[2]);l=eigh(matrix(hl),eigvals_only=True);print('target',l[:5],sum(l<0),flush=True)
