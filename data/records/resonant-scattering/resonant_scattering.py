"""Actual 3-D coupled quantum scattering with a 1:1 transverse resonance."""
import numpy as np
from scipy.special import expit
from scipy.linalg import eigh
import csv
omega=.9; lam=np.sqrt(2); c=2*np.pi/lam
k=.08; q=.04
# V=exp(-x^2)+omega^2*(y^2+w^2)/2 + exp(-x^2)*(k*x^2*y*w+q*y^4).
# QNF at weighted degree four: A I^2 =3 I^2/8; Weyl shift -3 h^2/32.
# x^2 -> -I/lam, so B=-k*P(y*w)/lam; y^4 -> projected q*y^4.
def matrices(n):
    # Compute products before projection on the square oscillator basis.
    a=np.diag(np.sqrt(np.arange(1,n+4)),1)
    y=(a+a.T)/np.sqrt(2*omega)
    y4=np.linalg.matrix_power(y,4)[:n,:n]; y=y[:n,:n]
    return np.kron(y,y),np.kron(y4,np.eye(n)),omega*(np.add.outer(np.arange(n),np.arange(n)).ravel()+1)
def approx(e,h,n=14):
    YW,Y4,en=matrices(n)
    lo=nlo=0.
    for N in range(n):
        ix=np.flatnonzero(np.isclose(en,omega*(N+1))); z=e-omega*(N+1)
        p=expit(c*z); i=z/lam
        Q=(3*i*i/8-3/32)*np.eye(len(ix))-k*i/lam*YW[np.ix_(ix,ix)]+q*Y4[np.ix_(ix,ix)]
        lo+=len(ix)*p; nlo-=c*p*(1-p)*np.trace(Q)
    return lo,lo+h*nlo
def negf(h,e,n,dx,L=5.5):
    YW,Y4,en=matrices(n); E=1+h*e
    grid=np.linspace(-L,L,int(round(2*L/dx))+1); dx=grid[1]-grid[0]
    t=h*h/(2*dx*dx); en*=h; YW*=h; Y4*=h*h
    z0=(E-en)/(2*t); z=np.empty(n*n,complex); op=(z0>0)&(z0<2)
    z[op]=1-z0[op]+1j*np.sqrt(z0[op]*(2-z0[op]))
    below=z0<=0; z[below]=1/(1-z0[below]+np.sqrt(z0[below]*(z0[below]-2)))
    above=z0>=2; z[above]=1/(1-z0[above]-np.sqrt(z0[above]*(z0[above]-2)))
    sigma=-t*z; gamma=-2*sigma.imag
    # y^4 and y*w conserve total parity, enabling two exact blocks.
    total=0
    for parity in [0,1]:
        ix=np.flatnonzero((np.add.outer(np.arange(n),np.arange(n)).ravel()%2)==parity)
        yw=YW[np.ix_(ix,ix)]; y4=Y4[np.ix_(ix,ix)]
        eye=np.eye(len(ix)); base=np.diag(E-en[ix]-2*t).astype(complex)
        prev=cross=None
        for j,x in enumerate(grid):
            bump=np.exp(-x*x); H=base-bump*(eye+k*x*x*yw+q*y4)
            if j==0:H-=np.diag(sigma[ix])
            else:H-=t*t*prev
            if j==len(grid)-1:H-=np.diag(sigma[ix])
            prev=np.linalg.inv(H); cross=prev.copy() if j==0 else (-t)*cross@prev
        total+=np.sum(gamma[ix,None]*gamma[None,ix]*abs(cross)**2)
    return total,dx
def run():
    rows=[]
    for h in [.24,.12,.06,.03]:
        for e in [0.,.75,1.5]:
            lo,nlo=approx(e,h)
            a,dx1=negf(h,e,6,h/4); b,dx2=negf(h,e,6,h/8); d,dx3=negf(h,e,6,h/16)
            r1=(b*dx1**2-a*dx2**2)/(dx1**2-dx2**2); r2=(d*dx2**2-b*dx3**2)/(dx2**2-dx3**2)
            fine,_=negf(h,e,8,h/16); ref=r2+fine-d
            row=dict(h=h,e=e,ref=ref,LOerr=lo/ref-1,NLOerr=nlo/ref-1,space=abs(r1/r2-1),basis=abs(fine/d-1))
            rows.append(row); print(row,flush=True)
    with open('resonant-scattering.csv','w') as f: w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
