"""Root actual outcome/command/bath/health kernel, no worker imports."""
import json
import numpy as np
from fractions import Fraction as F
h=.3;s=.96;c=.86;nu=.7
max_stationary=0.;max_prefix=0.;cases=0
for E in [1,3]:
  for f in [.2,.5,.7]:
    p=1-f;zstates=[(e,A) for e in range(E+1) for A in [0,1]]
    zcount=len(zstates); ready=np.array([int(e==E and A==1) for e,A in zstates])
    P=np.zeros((zcount,zcount))
    for j,(e,A) in enumerate(zstates):
      ne=min(E,e+1) if A else max(0,e-1)
      for na,prob in [(0,f),(1,p)]:P[j,zstates.index((ne,na))]=prob
    # Fully enumerate read, accept, imperfect flip, bath and subsequent health.
    K=np.zeros((2*zcount,2*zcount));activation=np.zeros(2*zcount)
    for j in range(zcount):
      for wi,w in enumerate([-1,1]):
        ix=2*j+wi
        readings=[(-1,(1-nu*w)/2),(1,(1+nu*w)/2)] if ready[j] else [(1,1.)]
        for y,py in readings:
          commands=[(0,1-h),(1,h)] if ready[j] and y==-1 else [(0,1.)]
          for command,pc in commands:
            activation[ix]+=py*pc*command
            flips=[(0,1-s),(1,s)] if command else [(0,1.)]
            for flip,pflip in flips:
              for bath,pbath in [(1,(1+c)/2),(-1,(1-c)/2)]:
                nw=w*((-1)**flip)*bath
                for k,ph in enumerate(P[j]):
                  K[ix,2*k+int(nw==1)]+=py*pc*pflip*pbath*ph
    def stationary(T):
      a=T.T-np.eye(len(T));a[-1]=1
      b=np.zeros(len(T));b[-1]=1
      return np.linalg.solve(a,b)
    pi=stationary(P);joint=stationary(K)
    D=c*(1-h*s*ready);beta=c*h*s*nu*ready
    v=np.linalg.solve(np.eye(zcount)-P.T*D,P.T@(beta*pi))
    mean=np.sum(joint.reshape(zcount,2)@np.array([-1,1]))
    rate=joint@activation
    max_stationary=max(max_stationary,abs(mean-v.sum()),abs(rate-h/2*(ready@pi-nu*ready@v)))
    init=np.arange(1,2*zcount+1,dtype=float);init/=init.sum()
    rho=init.reshape(zcount,2).sum(axis=1);vt=init.reshape(zcount,2)@np.array([-1,1])
    law=init.copy()
    for t in range(21):
      now=law.reshape(zcount,2)
      max_prefix=max(max_prefix,np.max(abs(now.sum(axis=1)-rho)),np.max(abs(now@np.array([-1,1])-vt)))
      bound=np.linalg.norm(vt-v,1)
      assert abs((1-mean)/2-(1-vt.sum())/2)<=bound/2+1e-12
      assert abs(law@activation-rate)<=h/2*(np.linalg.norm(rho-pi,1)+nu*bound)+1e-12
      law=law@K;vt=P.T@(D*vt+beta*rho);rho=P.T@rho
      cases+=1
assert max_stationary<1e-12 and max_prefix<1e-12
# Finite retarded prefix: E_j(u) for F=1+u on [0,u].
prefix_c=0.
for u in [F(1,5),F(1,2),F(1),F(2)]:
  e=[u**(j+1)/F(j+1)+u**(j+2)/F(j+2) for j in range(3)]
  H=F(3);kp=F(1,20)
  a=H+kp*e[1];b=-kp*e[0];g=kp*e[2]
  ap=kp*u*(1+u);bp=-kp*(1+u);gp=kp*u*u*(1+u)
  for v0 in [F(0),F(1,7),F(2,5)]:
    # Derivative terms from varying coefficients cancel exactly.
    assert ap*(1-u*v0)+bp*u+gp*v0==0
    assert a*a+b*g-H*H==2*H*kp*e[1]+kp*kp*(e[1]*e[1]-e[0]*e[2])
    prefix_c+=1
print(json.dumps({"full_event_prefix_cases":cases,"stationary_world_and_commanded_rate_residual":max_stationary,
"joint_prefix_projection_residual":max_prefix,"retarded_prefix_coefficient_exact_cases":prefix_c,
"scope":"same maintained body, actual command not success count; conditional prescribed outgoing source, not complete JT apparatus"},indent=2))
