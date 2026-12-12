"""Exact scalar-curvature Gaussian moments for the C3v quartic carrier."""
import json, numpy as np
from scipy.special import i0e,log_ndtr,erfc,logsumexp
from scipy.integrate import simpson
from numpy.polynomial.legendre import leggauss
R=json.load(open('soft-doublet.json'));l=R['lambda_soft'];b=R['scaled_quartic'];g=abs(R['scaled_cubic'])
def moment(mu,sig,p,conditioned,n):
 # Relative to the harmonic result at the true CBE reference curvature.
 if not conditioned and (b<=p*sig*sig/8 or mu<0):return None
 be=b if conditioned else b-p*sig*sig/8
 rad=max(2*g/be,(-2*np.log(1e-14)/be)**.25)
 ss,ww=leggauss(n);s=rad*(1+ss)/2;w=rad*ww/2
 f=np.log(w*s)-b*s**4+g*s**3+np.log(i0e(g*s**3))
 H=(s*s/2)
 if p==2:
  H=H[:,None]+H[None,:];f=f[:,None]+f[None,:]
 z=f-mu*H+.5*sig*sig*H*H
 if conditioned:z+=log_ndtr(mu/sig-sig*H)-log_ndtr(mu/sig)
 # Outer tail for each factor after strict quartic splitting (used only outside rad).
 one=np.sqrt(np.pi)/(4*np.sqrt(be/2))*erfc(np.sqrt(be/2)*rad**2)
 # Full one-body envelope: integrate 0..r0 with flat exp bound, then quartic.
 r0=2*g/be
 env=.5*r0*r0*np.exp(g*r0**3)+np.sqrt(np.pi)/(4*np.sqrt(be/2))
 return dict(value=float(np.exp(logsumexp(z))),analytic_tail=float(p*one*env**(p-1)),radius=float(rad))
if __name__=='__main__':
 out=[]
 for row in json.load(open('signed-posterior.json')):
  c=row['calls'];u=row['averaged_signed'][1]/l;sd=row['averaged_std'][1]/l
  def moments(sign,n):
   return [moment(u,sd,pp,sign,n) for pp in [1,2]]
  yes=moments(True,144);no=moments(False,144);coarse=moments(True,96)
  st=lambda v:float(np.sqrt(max(v[1]['value']-v[0]['value']**2,0))) if all(x is not None for x in v) else None
  rec=dict(calls=c,per_cut_sig=sd,branch_bad=row['prob_bad_soft'],threshold_mean=bool(sd*sd<8*b),threshold_second=bool(sd*sd<4*b),conditioned_mean=yes[0]['value'],conditioned_sd=st(yes),unconditioned=no,unconditioned_sd=st(no),relative_quadrature=max(abs(a['value']/bb['value']-1) for a,bb in zip(yes,coarse)),conditioned_tail=max(v['analytic_tail'] for v in yes))
  print(rec);out.append(rec)
 json.dump(out,open('doublet-moments.json','w'),indent=2)
