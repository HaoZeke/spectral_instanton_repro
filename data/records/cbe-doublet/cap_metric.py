"""Finite-menu matrix cap for nonlinear posterior rate utility; analytic 10D fixture."""
import itertools
import numpy as np
from numpy.polynomial.legendre import leggauss
v=.24
a=np.array([.066,.062,.060,.057,.055,.053,.051,.05])
n=10
t=1/1.09
def logm(c):
 p,m=1+c,1-c
 return -.5*np.log(1-v*v*p[0]*p[1])-.5*np.log(1-v*v*m[0]*m[1])+a@((1+c[2:])*a)
def moment(c):return np.exp(logm(c))
def grad(c):
 p,m=1+c,1-c
 g=a*a
 return moment(c)*np.r_[.5*v*v*(p[1]/(1-v*v*p[0]*p[1])-m[1]/(1-v*v*m[0]*m[1])),.5*v*v*(p[0]/(1-v*v*p[0]*p[1])-m[0]/(1-v*v*m[0]*m[1])),g]
def major(U,n_panels):
 # Loewner bounds: a diagonal specialization of all-Hermite monotone sums.
 s=np.array([grad(U*j/n_panels) for j in range(n_panels+1)])
 return s[:-1].mean(axis=0),s[1:].mean(axis=0)
all2=list(itertools.combinations(range(n),2))
P=moment(np.ones(n))-moment(np.zeros(n));best=max(all2,key=lambda ix:moment(t*np.isin(np.arange(n),ix)))
actual=(moment(t*np.isin(np.arange(n),best))-moment(np.zeros(n)))/P
for name,cap in [('universal',np.ones(n)),('menu',t*np.ones(n)),('exact-pair',t*np.isin(np.arange(n),best))]:
 lo,hi=major(cap,4096);d=t*np.isin(np.arange(n),best)
 assert (hi@d)/P>=actual-1e-12
 print(name,'bound of best-pair gain',float(hi@d/P),'quadrature width',float((hi-lo)@d/P))
 if name!='exact-pair':
  high=max(sum(t*hi[list(ix)])/P for ix in all2)
  n_pruned=sum(sum(t*hi[list(ix)])/P<actual for ix in all2)
  print('  menu upper',float(high),'pairs provably below best',n_pruned,'of',len(all2))
print('exact best',best,actual)
