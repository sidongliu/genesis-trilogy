"""Ten successive rounds on one physical field: no resets, Gaussian belief updated.

Known dynamics, full conditional state and binary64 arithmetic are supplied.
The one-round rule is greedy when reused, not a horizon-optimal controller.
"""
from pathlib import Path
import json
import numpy as np
from scipy.special import ndtr

HERE=Path(__file__).resolve().parent
L=8; N=L*L; DT=.5; MU=.1; NOISE=.001; D=.15
K=MU*np.eye(N)
for x in range(L):
    for y in range(L):
        i=x*L+y
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            K[i,i]+=1; K[i,((x+dx)%L)*L+(y+dy)%L]-=1
lam,V=np.linalg.eigh(K); decay=np.exp(-lam*DT); Q=-np.expm1(-2*lam*DT)/lam
def vector(ell):
    w=np.zeros((L,L)); w[:ell,:ell]=1/ell**2
    return V.T@w.reshape(-1)
a=vector(2); norm2=1/4; B=a/norm2
response=B*(-np.expm1(-lam*DT))/lam
alpha=float(a@response); U=D/alpha
h=np.array([vector(1),vector(2)]); costs=np.array([.001,.014])
future=a*decay
def benefit(m):return 2*D*np.maximum(abs(m)-D/2,0)
def meanbenefit(m,t):
    t=np.maximum(t,1e-15); x=(m-D/2)/t; y=(-m-D/2)/t
    phi=lambda z:np.exp(-z*z/2)/np.sqrt(2*np.pi)
    return 2*D*t*(phi(x)+x*ndtr(x)+phi(y)+y*ndtr(y))

def run(seed,runs=512,steps=10):
    rng=np.random.default_rng(seed)
    xpast=rng.normal(size=(runs,N))/np.sqrt(lam)
    old=xpast@a+np.sqrt(NOISE)*rng.normal(size=runs)
    prior=np.diag(1/lam)
    cr=prior@a; vr=a@cr+NOISE
    mu0=old[:,None]*(cr/vr)[None,:]
    cov0=prior-np.outer(cr,cr)/vr
    x0=xpast*decay+rng.normal(size=(runs,N))*np.sqrt(Q)
    mu0*=decay; cov0=cov0*decay[:,None]*decay[None,:]+np.diag(Q)
    bath=rng.normal(size=(steps,runs,N))*np.sqrt(Q)
    reader=rng.normal(size=(steps,runs,2))*np.sqrt(NOISE)
    output={}
    for mode in ['adaptive','none','fine','coarse']:
        x=x0.copy(); mstate=mu0.copy(); cov=np.broadcast_to(cov0,(runs,N,N)).copy()
        risk=np.zeros(runs); work=np.zeros(runs); reads=np.zeros(runs); active=np.zeros(runs)
        residual=[]; minconditional=1.
        for t in range(steps):
            m=mstate@future
            sh=np.einsum('bij,kj->bik',cov,h)
            vz=np.einsum('ki,bik->bk',h,sh)+NOISE
            kf=np.einsum('i,bik->bk',future,sh)
            q=kf*kf/vz
            scores=meanbenefit(m[:,None],np.sqrt(q))-benefit(m[:,None])-costs
            if mode=='adaptive':
                j=np.argmax(np.column_stack([np.zeros(runs),scores]),axis=1)-1
            else:j=np.full(runs,{'none':-1,'fine':0,'coarse':1}[mode])
            z=x@h.T+reader[t]
            for ell in [0,1]:
                sel=j==ell
                innovation=z[sel,ell]-mstate[sel]@h[ell]
                residual.extend((innovation/np.sqrt(vz[sel,ell])).tolist())
                gain=sh[sel,:,ell]/vz[sel,ell,None]
                mstate[sel]+=gain*innovation[:,None]
                cov[sel]-=sh[sel,:,ell,None]*sh[sel,None,:,ell]/vz[sel,ell,None,None]
            m=mstate@future
            u=-U*np.sign(m)*(abs(m)>D/2)
            xnext=x*decay+u[:,None]*response+bath[t]
            y=xnext@a
            risk+=y*y+np.where(j<0,0,costs[np.maximum(j,0)])
            work+=u*((xnext-x)@B)
            reads+=(j>=0); active+=(u!=0)
            mstate=mstate*decay+u[:,None]*response
            cov=cov*decay[None,:,None]*decay[None,None,:]+np.diag(Q)[None,:,:]
            x=xnext
            minconditional=min(minconditional,float(np.min(np.einsum('i,bij,j->b',a,cov,a))))
        metric=lambda arr:dict(mean=float(np.mean(arr)/steps),se=float(np.std(arr/steps,ddof=1)/np.sqrt(runs)))
        output[mode]=dict(risk_per_round=metric(risk),work_per_round=metric(work),
                          reads_per_round=metric(reads),activations_per_round=metric(active),
                          normalized_innovation_second_moment=float(np.mean(np.array(residual)**2)) if residual else None,
                          min_conditional_target_variance=minconditional)
    return output

out=dict(model='8x8 real lattice; known plant, full Gaussian conditional state; ten rounds with no reset',
         covariance_scalars=N*(N+1)//2,mean_scalars=N,
         binary64_mean_covariance_bits=64*(N+N*(N+1)//2),
         excluded_registers='plant/eigenvectors/program/sensors and arithmetic workspace',
         warning='Finite numerical run, not stationary or long-horizon optimality proof; not the one-record 16-bit controller.',seeds=[])
for seed in [88101,88102,88103]:
    result=run(seed);out['seeds'].append(dict(seed=seed,runs=512,rounds=10,results=result))
    print(seed,json.dumps(result),flush=True)
(HERE/'RUNNING.json').write_text(json.dumps(out,indent=2)+'\n')
