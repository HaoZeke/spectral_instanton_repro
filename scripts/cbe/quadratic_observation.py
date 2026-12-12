"""Acquisition in candidate observation space; no latent dense covariance needed by score."""
import math
import numpy as np
import scipy.linalg as la

def acquisition(goal_gradient, goal_hessian_action, cross_cov, observation_cov):
    """Returns exact expected variance reduction for a quadratic Gaussian goal."""
    L=la.cholesky(observation_cov,lower=True)
    U=la.solve_triangular(L,cross_cov.T,lower=True).T
    g=U.T@goal_gradient
    J=U.T@goal_hessian_action(U)
    return float(g@g), float(.5*np.sum(J*J))

def validate():
    # Real marginal contrasts calibrated only for unit testing. These are not
    # data from an oracle nor a GPRidge fit.
    V=np.array([[2.,.25],[.25,1.]])
    D=np.array([[1.,.2],[-.15,.6]])
    N=np.diag([.25,.75])
    K=D@V@D.T+N
    P=V@D.T
    a=np.array([.4,-.2])
    H=np.array([[.1,1.7],[1.7,-.45]])
    U=la.solve_triangular(la.cholesky(K,lower=True),P.T,lower=True).T
    C=V-U@U.T
    mu=.5*np.trace(H@V)
    r,w=np.polynomial.hermite.hermgauss(4)
    l,q=acquisition(a,lambda x:H@x,P,K)
    assert q>0.
    tot=avgpost=0.
    for i in range(4):
        for j in range(4):
            y=math.sqrt(2)*np.array([r[i],r[j]]);m=U@y
            c=(a@m+.5*m@H@m+.5*np.trace(H@C))
            v=(a+H@m)@C@(a+H@m)+.5*np.trace(H@C@H@C)
            weight=w[i]*w[j]/np.pi
            tot+=weight*(c-mu)**2
            avgpost+=weight*v
    var=a@V@a+.5*np.trace(H@V@H@V)
    assert abs(tot-(l+q))<1e-13
    assert abs(var-tot-avgpost)<1e-13
    zero,positive=acquisition(np.zeros_like(a),lambda x:H@x,P,K)
    assert zero==0. and positive==q
    # A complementary pair can reveal curvature that no member alone reveals.
    X=np.array([[0.,1.],[1.,0.]])
    a*=0.; I=np.eye(2)
    singles=[sum(acquisition(a,lambda x:X@x,I[:,i:i+1],I[:1,:1])) for i in range(2)]
    joint=sum(acquisition(a,lambda x:X@x,I,I))
    assert singles==[0.,0.] and joint==1.
    print(dict(linear=l,quadratic=q,independent_quadrature=tot,
               law_total_variance_error=abs(var-tot-avgpost),
               bilinear_singles=singles,bilinear_joint=joint))
if __name__=='__main__': validate()
