"""Analytic GP cross-kernel / Ward transport checks; also derive a normalized probe scale."""
from gatecurv import *
import sympy as sp

g0=new(seed); ell=g0.model.length_scale; w=g0.to_z(x)/ell
_,gs,hs0,_=g0.model.posterior(g0.to_z(x),hessian=True,variance=False)
rg=np.random.default_rng(20261211)
A=rg.normal(size=(4,N,d,d));A=(A+A.transpose(0,1,3,2))/2
AA,b=ward_fun(A);c=rg.normal(size=(4,N))
orig=np.einsum('tijk,ijk->t',A,ward.ward(gs*M,hs0))
fixed=np.einsum('tijk,ijk->t',AA,hs0)+np.einsum('tid,id->t',b,gs)
assert np.max(abs(fixed-orig))<1e-12
es=g0.model.posterior(g0.to_z(x),variance=False)[0]
cov=fun_cross(w,g0.model._w,AA/ell**2,b/ell,c)
lhs=cov@g0.model._alpha
rhs=fixed+c@es
print('native conditional mean contraction and Ward error',np.max(abs(lhs-rhs)),np.max(abs(orig-fixed)))
assert np.allclose(lhs,rhs,rtol=1e-8,atol=1e-12)
# Independent closed form for 1D f'' at a point and g at its mirror pair.
r=sp.symbols('r',real=True)
gain=2*r**2*(3-r**2)**2*sp.exp(-r**2)/(1-(1-4*r**2)*sp.exp(-2*r**2))
assert sp.series(gain,r,0,6).removeO()==3-sp.Rational(5,6)*r**4
print('normalized pair, noiseless gain near zero',sp.series(gain,r,0,8))
print('noise-leading r_*=(3 nu/10)^(1/6); physical z step at seed',ell*(.3*g0.model.jitter)**(1/6))
