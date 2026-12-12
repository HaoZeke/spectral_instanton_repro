"""No-extra-call C3v forbidden-gradient diagnostic on archived CBE orbit."""
from symmetry import *
from scipy.linalg import norm
_,tr,p0,R0=cyclic()[0]
_,p1,R1=mirror(tr,p0,R0)
def repr_mat(p,r):
 X=np.eye(d).reshape(6,3,d)[p]
 return np.einsum('ijk,jl->ilk',X,r).reshape(d,d)
G=repr_mat(p0,R0);J=repr_mat(p1,R1)
group=[np.linalg.matrix_power(G,k) for k in range(3)]+[J@np.linalg.matrix_power(G,k) for k in range(3)]
P=np.mean(group,axis=0);Q=np.eye(d)-P
fg=p.gradients(x);hz=massh(p.hessians(x))
# An upper diagnostic for first-order force drift from residual shape defect;
# the Hessian norm at the bead is not a rigorous neighborhood Lipschitz bound.
ma=p.MASSES.reshape(-1,3)[:,0];xc=xyz(x);xc=(xc-(xc*ma[None,:,None]).sum(1)[:,None,:]/ma.sum()).reshape(N,d)
geom=xc@Q.T
grad=fg@Q.T
def rms(A):return float(np.sqrt(np.mean(A*A)))
row=dict(rank=int(np.rint(np.trace(Q))),cart_error_rms=rms(grad),mass_error_rms=rms((fg/M)@Q.T),cart_er_max=float(np.max(abs(grad))),geom_defect_nom=float(np.max(np.linalg.norm(geom,axis=1))),
 trace_normalized_cart_rms=float(norm(grad)/np.sqrt(N*np.trace(Q))),site_force_rms=rms(fg),site_force_forbidden_relative=float(norm(grad)/norm(fg)),first_order_mass_drift_envelope=float(max(np.linalg.norm(v,2)*np.linalg.norm(z*M) for v,z in zip(hz,geom))))
print(row);json.dump(row,open('symmetry-noise.json','w'),indent=2)
