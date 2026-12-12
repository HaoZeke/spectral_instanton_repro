"""Finite-chart calibration diagnostics and conservative Gaussian-ellipsoid bands.
The nominal posterior band concerns the finite learned model, not the physical rate.
"""
import json,numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2
import disk_acquire as poly
import disk_pwl as pwl

def calc(rule,mu,S,r,n=None,na=None):
 f,l=rule(r) if n is None else rule(r,n,na)
 v=np.maximum(np.einsum('ij,jk,ik->i',f,S,f),0)
 a=l+f@mu;w=a+.5*v
 k=np.linalg.matrix_rank(S);radius=np.sqrt(chi2.ppf(.95,k));dv=radius*np.sqrt(v)
 return np.array([logsumexp(a),logsumexp(w),logsumexp(a-dv),logsumexp(a+dv),
                  logsumexp(w[:,None]+w[None,:]+f@S@f.T)])

def proportion(l1,l2):
 # Outside relative share, no subtractive cancellation.
 return float(-np.expm1(min(l1-l2,0)))

def process(k,m,file):
 a=json.load(open(file));y=np.asarray(a['reference'][0]); truth=y[0]+a['reference'][1]['4.0'];out={}
 for alg,data in a.items():
  if alg in ('reference','heldout'):continue
  rows=[]
  for t in data:
   u=np.asarray(t['mean']);S=np.asarray(t['covariance'])
   c=calc(m.rule,u,S,2.);s=calc(m.rule,u,S,4.)
   f=calc(m.rule,u,S,4.,16 if k=='pwl' else 60,20)
   dd={}
   if t['diagnostic'] is not None:
    ig=t['diagnostic'];best=max(row[1] for row in ig[2])
    if best>ig[3] and ig[4]>ig[3]:
     lvg=best+np.log(-np.expm1(ig[3]-best));lvt=ig[4]+np.log(-np.expm1(ig[3]-ig[4]))
     dd['log10_best_pair_explain_fraction_at_start']=float((lvg-lvt)/np.log(10))
   rows.append(dict(calls=t['calls'],posterior_mean_outside_s2=proportion(c[1],s[1]),posterior_product_second_moment_touching_shell=proportion(c[4],s[4]),point_mass_outside_s2=proportion(c[0],s[0]),point_error=float(s[0]-truth),predictive_mean_error=float(s[1]-truth),ellipsoid_log_interval_rel_truth=[float(s[2]-truth),float(s[3]-truth)],quad_refine_max_log_diff=float(np.max(abs(f-s))),**dd))
  out[alg]=rows
 return out
if __name__=='__main__':
 result={k:process(k,m,file) for k,m,file in [('poly',poly,'disk-acquire.json'),('pwl',pwl,'disk-pwl.json')]}
 json.dump(result,open('disk-diagnostics.json','w'),indent=2)
 for k,x in result.items():
  print(k)
  for alg,v in x.items():
   print(alg,[(d['calls'],round(d['point_error'],4),round(d['predictive_mean_error'],4),round(d['posterior_mean_outside_s2'],5),d.get('log10_best_pair_explain_fraction_at_start')) for d in v])
