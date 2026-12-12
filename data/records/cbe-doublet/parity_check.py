from gatepilot import *
from scipy.linalg import norm
ix=(-np.arange(N))%N
BB=B.reshape(N*d,-1)
J=BB.T@B[ix].reshape(N*d,-1)
for tag,h in [('true',massh(p.evaluate(x,2)[2])),('seed',massh(new(np.arange(0,33,4)).mean_pes(x,2)[2]))]:
 H=matrix(h)
 print(tag,'comm',norm(H@J-J@H)/norm(H),'involution',norm(J@J-np.eye(len(J))))
 for s in [+1,-1]:
  _,P=eigh(J)
  Q=P[:,:np.count_nonzero(eigh(J,eigvals_only=True)<0)] if s<0 else P[:,np.count_nonzero(eigh(J,eigvals_only=True)<0):]
  l=eigh(Q.T@H@Q,eigvals_only=True)
  print(tag,s,int(np.count_nonzero(l<0)),l[:7])
