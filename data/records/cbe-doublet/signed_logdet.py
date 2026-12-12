"""Estimate dominant amplitude error with symmetry-clamped cubic interpolation, no extra H."""
from signed_replay import *
from scipy.interpolate import CubicSpline,PchipInterpolator
a=np.load('reference-bracket.npz'); ar=a['out']
ss=np.linspace(0,4,33); phis=np.linspace(0,np.pi/3,5);ld0=np.log(abs(lam[hard])).sum()
def integ(v):
 return simpson(simpson(v*ss[None,:],x=ss,axis=-1),x=phis)/(np.pi/3)
ref=integ(np.exp(-ar[:,:,0]-.5*(ar[:,:,1]-ld0)+(ar[:,:,2]-fg0[1])))
out={}
for stride in [2,4,8,16]:
 data=np.load('replay-%s.npy'%stride); lds=ar[:,::stride,1]
 preds={'linear':data[:,:,3],
        'pchip':PchipInterpolator(ss[::stride],lds,axis=1)(ss),
        'symmetry_clamped':CubicSpline(ss[::stride],lds,axis=1,bc_type=((1,np.zeros(len(phis))), 'not-a-knot'))(ss),
        'not_a_knot':CubicSpline(ss[::stride],lds,axis=1)(ss)}
 out[stride]={}
 for label,ld in preds.items():
  gain=integ(np.exp(-data[:,:,0]-.5*(ld-ld0)+data[:,:,4]-fg0[1]))
  row=dict(factor=gain,rel_error=gain/ref-1,max_log_amp_error=.5*np.max(abs(ld-ar[:,:,1])))
  print(stride,label,row);out[stride][label]=row
json.dump(out,open('signed-logdet.json','w'),indent=2)
