"""Finite source blind spot and actual mixed-port completion, informed check."""
import numpy as np
from scipy.linalg import eigvalsh
from math import log, sqrt, ceil

I=np.eye(2); Z=np.diag([1.,-1.]); X=np.array([[0.,1.],[1.,0.]])
P1=(I-Z)/2
E0,omega,g,v=1.,2.,.25,.6
H=E0*np.eye(4)+omega*np.kron(P1,I)+g*np.kron(Z,Z)
O=E0*I+omega*P1
delta=max(abs(eigvalsh(H-np.kron(O,I))))
assert abs(delta-abs(g))<1e-14
rho=np.diag([1.,0.,0.,0.]); sig=np.diag([0.,1.,0.,0.])
ptrace=lambda a: np.einsum('abcb->ac',a.reshape(2,2,2,2))
assert np.max(abs(ptrace(rho)-ptrace(sig)))==0
assert abs(np.trace(H@(rho-sig))-2*g)<1e-14

# Source bits A,B; independent mixed record ports EA,EB.
eta=(I+v*Z)/2
U=np.zeros((16,16))
for j in range(16):
    a,b,ea,eb=[(j>>k)&1 for k in [3,2,1,0]]
    out=(a<<3)+(b<<2)+((ea^a)<<1)+(eb^b)
    U[out,j]=1
assert np.max(abs(U.T@U-np.eye(16)))==0
assert np.max(abs(U@np.kron(H,np.eye(4))-np.kron(H,np.eye(4))@U))==0
effects={y:(I+y*v*Z)/2 for y in [-1,1]}
score=lambda a,b: E0+omega*(1-a/v)/2+g*a*b/v**2
weighted=np.zeros((4,4))
for a in [-1,1]:
    for b in [-1,1]:
        weighted += score(a,b)*np.kron(effects[a],effects[b])
assert np.max(abs(weighted-H))<1e-14
max_res=0.
# Compare entire unnormalized source instruments on all 16 matrix units.
for j in range(4):
    for k in range(4):
        basis=np.zeros((4,4));basis[j,k]=1
        joint=U@np.kron(basis,np.kron(eta,eta))@U.T
        for a in [-1,1]:
            for b in [-1,1]:
                ea=(1-a)//2;eb=(1-b)//2;port=2*ea+eb
                actual=joint[np.arange(4)*4+port][:,np.arange(4)*4+port]
                expected=np.diag(np.diag(basis)*np.diag(np.kron(effects[a],effects[b])))
                max_res=max(max_res,np.max(abs(actual-expected)))
assert max_res<1e-14

width_single=omega/v
width_full=omega/v+2*abs(g)/v**2
scores=[score(a,b) for a in [-1,1] for b in [-1,1]]
assert max(scores)-min(scores) <= width_full+1e-14
zeta=.05; eps=.5
n_single=ceil(width_single**2*log(2/zeta)/(2*(eps-delta)**2))
n_full=ceil(width_full**2*log(2/zeta)/(2*eps**2))
for eta_gain in [.01,.1,.5,.9]:
    d=eta_gain*log((1+eta_gain)/(1-eta_gain))
    outp=(I+eta_gain*X)/2;outm=(I-eta_gain*X)/2
    lam,Q=np.linalg.eigh(outp)
    lp=Q@np.diag(np.log(lam))@Q.T
    lam,Q=np.linalg.eigh(outm)
    lm=Q@np.diag(np.log(lam))@Q.T
    assert abs(np.trace(outp@(lp-lm))-d)<1e-14
print('partial-source delta',delta,'same-output energy diameter',float(np.trace(H@(rho-sig))))
print('full-instrument residual',max_res,'decoded operator residual',np.max(abs(weighted-H)))
print('one-port width',width_single,'full conservative width',width_full,'full actual width',max(scores)-min(scores))
print('confidence .95 error .5: n_single',n_single,'n_full',n_full)
print('PASS: blind-pair, bounded source, physical completion and copy bounds')
