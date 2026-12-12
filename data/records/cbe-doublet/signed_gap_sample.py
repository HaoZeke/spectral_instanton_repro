"""Measure (do not certify) true principal block gaps on three segments per replay midpoint."""
from signed_replay import *
import sys
a=np.load('reference-bracket.npz'); ar=a['out']; zrows=a['zrows']
ss=np.linspace(0,4,33); phis=np.linspace(0,np.pi/3,5); lp=np.sqrt(abs(lam[hard]))
stride=int(sys.argv[1]) if len(sys.argv)>1 else 8
out=[]; center_only="--center" in sys.argv; blended="--blend" in sys.argv
for i,phi in enumerate(phis):
 v=(EB@np.array([np.cos(phi),np.sin(phi)]))*rth
 for j in range(stride//2,33,stride):
  s=ss[j]; a0=j//stride*stride; a1=a0+stride; ds=ss[a1]-ss[a0]; h=(s-ss[a0])/ds
  zp=(.5*(zrows[i,a0,0]+zrows[i,a1,0])+ds*.125*(zrows[i,a0,1]-zrows[i,a1,1]))
  zt=zrows[i,j,0]; t=q+s*v; fs,gp=ef(t+zp)
  # Nearest left anchor basis, common for x/u splitting at this node.
  if center_only:
   Uloc=np.eye(len(lp));pl=lp
  else:
   da=hardH(q+ss[a0]*v+zrows[i,a0,0])
   if blended:da=(da+hardH(q+ss[a1]*v+zrows[i,a1,0]))/2
   ll,Uloc=eigh(da,check_finite=False)
   assert ll[0]<0<ll[1]
   pl=np.sqrt(abs(ll))
  hg=(Uloc.T@gp)/pl
  e=F.T@(zt-zp).ravel()
  ex=e-Uloc[:,0]*(Uloc[:,0]@e)
  eu=e-ex
  alpha=np.inf; beta=np.inf; J=[]
  for k,o in enumerate([0*e,e,ex,eu,e/2,ex/2,eu/2]):
   D=hardH(t+zp+(F@o).reshape(q.shape)); X=(Uloc.T@D@Uloc)/pl[:,None]/pl[None,:]
   aa=float(eigh(X[1:,1:],subset_by_index=[0,0],eigvals_only=True,check_finite=False)[0]); bb=float(-X[0,0])
   alpha=min(alpha,aa);beta=min(beta,bb);J.append([aa,bb])
   if k==0:
    _,ld=ldlval(D); dif=ld-ar[i,j,1]
  L=fs-.5*np.dot(hg[1:],hg[1:])/alpha if alpha>0 and beta>0 else None
  H=fs+.5*hg[0]**2/beta if alpha>0 and beta>0 else None
  row=dict(i=i,j=j,s=s,alpha=alpha,beta=beta,bracket=[L,H],truth=float(ar[i,j,0]),err_actual_hessian_logdet=float(dif),samples=J)
  print({k:v for k,v in row.items() if k!='samples'},flush=True)
  out.append(row)
json.dump(out,open(('signed-gap-center-%s.json' if center_only else ('signed-gap-blend-%s.json' if blended else 'signed-gap-local-%s.json'))%stride,'w'),indent=2)
