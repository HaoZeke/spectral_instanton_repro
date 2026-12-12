import numpy as np, json, sys
from scipy.integrate import solve_ivp, quad
W0,KAPPA=0.9,-0.3
lam=np.sqrt(2); c=2*np.pi/lam; wtop=W0*np.sqrt(1+KAPPA)
om2=lambda x: W0*W0*(1+KAPPA*np.exp(-x*x))
def orbit(d):
    E=1-d; xt=np.sqrt(-np.log(E))
    W=2*quad(lambda x: np.sqrt(max(2*(np.exp(-x*x)-E),0)),-xt,xt,limit=200)[0]
    tau=2*quad(lambda x: 1/np.sqrt(max(2*(np.exp(-x*x)-E),1e-300)),-xt,xt,limit=400,points=[-xt,xt])[0]
    def f(t,s):
        x,v,y1,p1,y2,p2=s
        return [v,-2*x*np.exp(-x*x),p1,om2(x)*y1,p2,om2(x)*y2]
    sol=solve_ivp(f,[0,tau],[-xt,0,1,0,0,1],rtol=1e-11,atol=1e-12)
    m=sol.y[:,-1]; tr=m[2]+m[5]
    nu=np.arccosh(tr/2)
    return W,tau,nu,abs(sol.y[0,-1]+xt)
ds=np.linspace(1e-4,0.95,120)
rows=[orbit(d) for d in ds]
W=np.array([r[0] for r in rows]); TAU=np.array([r[1] for r in rows]); NU=np.array([r[2] for r in rows])
print("closure max",max(r[3] for r in rows))
print("tau(0)->c", TAU[0], c, " nu(0)/(c wtop)", NU[0]/(c*wtop))
from scipy.interpolate import CubicSpline
Ws=CubicSpline(np.r_[0,ds],np.r_[0,W]); NUs=CubicSpline(np.r_[0,ds],np.r_[c*wtop,NU])
A0=lambda d: 1/(2*np.sinh(NUs(d)/2))
def F0(tau,nmax=200):
    k=np.pi/c; M=k/np.sin(np.pi*tau/c)
    return sum(np.exp(-tau*wtop*(n+.5)) for n in range(nmax))*M
def PP0():  # residue of F0 at u=0 : Z0(c)
    return sum(np.exp(-c*wtop*(n+.5)) for n in range(200))
print("A0(0) vs Z0(c):",A0(0.0),PP0())
from numpy.polynomial.legendre import leggauss
xg,wg=leggauss(40)
def KLO(tau,hb):
    edges=np.linspace(0,0.95,400); s=0
    for a,b in zip(edges[:-1],edges[1:]):
        d=0.5*(b-a)*xg+0.5*(a+b)
        s+=0.5*(b-a)*np.dot(wg,np.exp((tau*d-Ws(d))/hb)*A0(d))
    u=c-tau
    if abs(u)<1e-9: u=1e-9
    return tau/hb*s+tau*(F0(tau)-PP0()/u)
out={}
for hb in [0.24,0.12,0.06]:
    for r in [0.8,0.95,1.0,1.05,1.3]:
        out[f"{hb},{r}"]=KLO(r*c+ (1e-7 if r==1.0 else 0),hb)
json.dump(out,open(sys.argv[1],"w"),indent=0); print(out)
