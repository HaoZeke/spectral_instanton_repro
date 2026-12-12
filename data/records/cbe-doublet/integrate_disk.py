"""Convergence of finite-disk actual-CBE conditional integral (no external tail claim)."""
import json,numpy as np
from scipy.integrate import simpson
rows=json.load(open('continue-fine.json'))
assert len(rows)==5 and all(len(r)==33 for r in rows) and all(j['compatible'] for r in rows for j in r)
out={}
for d,a in [(1,1),(2,2),(4,2)]:
 r=[v[::d] for v in rows][::a];s=np.array([v['s'] for v in r[0]])
 theta=np.array([v[0]['angle'] for v in r])
 S=np.array([[v['S'] for v in row] for row in r]);L=np.array([[v['log_amp'] for v in row] for row in r]);G=np.array([[v['log_gauge'] for v in row] for row in r])
 z={}
 for name,log in [('action',0),('hard',L),('hard_and_gauge',L+G)]:
  F=s*np.exp(-S+log);I=simpson(F,x=s,axis=1)
  z[name]=float(simpson(I,x=theta)/(theta[-1]-theta[0]))
 z['max_hard_residual']=max(v['hard_error'] for row in r for v in row)
 z['action_at_outer']=[float(S[:,-1].min()),float(S[:,-1].max())]
 z['gauge_log_range']=[float(G.min()),float(G.max())]
 out[f'{len(s)}x{len(theta)}']=z
print(json.dumps(out,indent=2));json.dump(out,open('disk-integrals.json','w'),indent=2)
