"""Independently relax all hard modes of the frozen-orbit action, with signed inertia audit."""
from soft_doublet import *
from scipy.linalg import solve,ldl
Fv=F.reshape(N,d,-1)
KT=dt*(Fv.reshape(N*d,-1).T@((K@F.reshape(N,-1)).reshape(N*d,-1)))
# Single collective affine-slice gauge, in mass-weighted coordinates.
freq=2*np.pi*np.fft.fftfreq(N,d=dt);freq[N//2]=0.
O=[np.cross(np.eye(3)[i],np.eye(3)).T for i in range(3)]
tt=[np.tile(np.tile(np.eye(3)[i],6)*M,(N,1)).ravel() for i in range(3)]
def gauge(t):
 st=np.fft.ifft(1j*freq[:,None]*np.fft.fft(t,axis=0),axis=0).real
 G=np.column_stack(tt+[(t.reshape(N,6,3)@m.T).ravel() for m in O]+[st.ravel()])
 d,l=np.linalg.slogdet(U.T@G)
 return int(d),float(l)
fg0=gauge(q)
def hardH(t):
 h=massh(p.hessians(t/M));Hcorr=dt*np.einsum('ndb,ndk,nkc->bc',Fv,h,Fv,optimize=True)
 return KT+Hcorr
def ldlval(A):
 _,D,_=ldl(A,lower=True,hermitian=True,check_finite=False)
 ix=np.flatnonzero(np.diag(D,1))
 d=np.diag(D).copy()
 for i in ix:d[i:i+2]=np.linalg.eigvalsh(D[i:i+2,i:i+2])
 return int(sum(d<0)),float(np.log(abs(d)).sum())
def step(t,z,tol):
 old=hardg(t+z);o=np.linalg.norm(old)
 J=hardH(t+z)
 dz=F@solve(J,-old,assume_a='sym',check_finite=False)
 for j in range(13):
  zz=z+dz.reshape(N,d)*2**(-j)
  if np.linalg.norm(hardg(t+zz))<o:return zz
 return z

def line(theta,rs):
 v=EB@np.array([np.cos(theta),np.sin(theta)])
 z=np.zeros_like(q);last=None
 for r in rs:
  t=q+rth*r*v
  for k in range(12):
   err=np.linalg.norm(hardg(t+z),np.inf)
   if err<1e-10:break
   z1=step(t,z,1e-10)
   if np.all(z1==z):break
   z=z1
  err=np.linalg.norm(hardg(t+z),np.inf)
  s=S(t+z)
  n,l=ldlval(hardH(t+z))
  fg=gauge(t+z)
  row=dict(sign_gauge=fg[0], log_gauge=fg[1]-fg0[1],angle=float(theta),s=float(r),iterations=k,hard_error=float(err),hard_neg=n,compatible=bool(n==1 and err<1e-9 and fg[0]==fg0[0]),S=float(s),logdet=l,log_amp=float(-(l-np.log(abs(lam[hard])).sum())/2))
  print(row,flush=True)
  yield row
  if not row['compatible']:
   break
if __name__=='__main__':
 rs=np.linspace(0,4,33)
 out=[]
 for t in np.linspace(0,np.pi/3,5):
  out.append(list(line(t,rs)))
  json.dump(out,open('continue-fine.json','w'),indent=2)
