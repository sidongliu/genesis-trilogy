"""Joint exact finite-kernel check; no equilibrium/world resets in continuation."""
import json, math
from pathlib import Path
import numpy as np
from scipy.stats import binom

def kernel(E, fail):
    states=[(e,a) for e in range(E+1) for a in (0,1)]
    ix={z:i for i,z in enumerate(states)}
    P=np.zeros((len(states),len(states)))
    for i,(e,a) in enumerate(states):
        ep=min(E,e+1) if a else max(0,e-1)
        for ap,weight in [(0,fail),(1,1-fail)]:
            P[i,ix[ep,ap]]=weight
    return states,P

def stationary(P):
    n=len(P)
    mat=P.T-np.eye(n)
    mat[-1]=1
    rhs=np.zeros(n);rhs[-1]=1
    return np.linalg.solve(mat,rhs)

def solve(E,fail,c=.9,h=.4,nu=.8,N=16,q=.0404888):
    states,P=kernel(E,fail);pi=stationary(P)
    ready=np.array([float(e==E and a==1) for e,a in states])
    s=(1+math.exp(-math.pi**2/(8*N)))/2
    D=c*(1-h*s*ready);B=c*h*s*nu*ready
    v=np.linalg.solve(np.eye(len(P))-P.T@np.diag(D),P.T@(B*pi))
    pol=float(v.sum());rho=float(ready@pi)
    rate=h/2*(rho-(1-q)*nu*float(ready@v))
    loss=.5-(1-q)*pol/2
    average_pol=c*h*s*nu*rho/(1-c+c*h*s*rho)
    return dict(E=E,fail=fail,c=c,h=h,nu=nu,N=N,q=q,s=s,
                availability=rho,polarization=pol,loss=loss,coupling_rate=rate,
                average_availability_polarization=average_pol,
                average_availability_loss=.5-(1-q)*average_pol/2,
                source_energy_increment=rate*math.pi**2/(16*N)),states,P,pi,D,B,v

def readiness_mean(E,fail):
    states,P=kernel(E,fail)
    target=states.index((E,1))
    ids=[i for i in range(len(states)) if i!=target]
    times=np.linalg.solve(np.eye(len(ids))-P[np.ix_(ids,ids)],np.ones(len(ids)))
    return float(times[ids.index(states.index((0,0)))])
    
def credit_check(M=2,fail=.2,detection=.3,decrement=.5):
    local=[(a,v) for a in (0,1) for v in range(M+1)]
    ix={z:i for i,z in enumerate(local)}
    one=np.zeros((len(local),len(local)))
    for i,(a,v) in enumerate(local):
        # Detection precedes new failure, repair uses the old counter.
        detlaw=[(0,1-detection),(1,detection)] if a else [(0,1.)]
        liveprob=1-fail if a or v>0 else 0.
        for detected,pd in detlaw:
            newlaw=[(min(M,v+1),1.)] if detected else [(v,1-decrement),(max(0,v-1),decrement)]
            for vp,pv in newlaw:
                for ap,pa in [(0,1-liveprob),(1,liveprob)]:
                    one[i,ix[(ap,vp)]]+=pd*pv*pa
    full=np.kron(one,one);target=0
    assert full[target,target]==1
    probability=float(np.min(np.linalg.matrix_power(full,M+1)[:,target]))
    zeta=(1-detection)**2
    bound=(zeta*decrement**2)**M*zeta*fail**2
    assert probability>=bound-1e-15
    ids=list(range(1,len(full)))
    radius=float(max(abs(np.linalg.eigvals(full[np.ix_(ids,ids)]))))
    assert radius<1
    return dict(M=M,min_block_absorption=probability,proved_block_lower_bound=bound,
                transient_spectral_radius=radius,
                old_final_step_can_replenish_zero_credit_probability=detection**2*fail**2)

def main():
    checks=[]
    for E in [1,2,4,8]:
        for fail in [.2,.5,.7]:
            row,states,P,pi,D,B,v=solve(E,fail)
            assert np.all(pi>=-1e-14) and abs(pi.sum()-1)<1e-13
            assert np.max(abs(P.T@pi-pi))<1e-13
            assert np.max(abs(v-P.T@(D*v+B*pi)))<1e-13
            assert 0<row["polarization"]<=.8 and row["coupling_rate"]>0
            # Full joint (health,W) stochastic kernel, not only its moments.
            m=len(P);full=np.zeros((2*m,2*m))
            for i,w in [(i,w) for i in range(m) for w in (-1,1)]:
                origin=2*i+(w==1)
                mean=D[i]*w+B[i]
                for j in range(m):
                    full[origin,2*j]=P[i,j]*(1-mean)/2
                    full[origin,2*j+1]=P[i,j]*(1+mean)/2
            assert np.max(abs(full.sum(axis=1)-1))<1e-13
            joint=stationary(full)
            moment=joint[1::2]-joint[::2]
            assert np.max(abs(moment-v))<1e-12
            # Continue actual distribution from failed register-zero body, W uniform.
            initial=np.zeros(2*m);initial[0:2]=.5
            rho0=np.zeros(m);rho0[0]=1
            v0=np.zeros(m)
            residual=0.
            for t in range(300):
                initial=full.T@initial
                v0=P.T@(D*v0+B*rho0);rho0=P.T@rho0
                residual=max(residual,float(np.max(abs(initial[1::2]-initial[::2]-v0))))
            assert residual<1e-12
            row["joint_vs_moment_max_residual"]=residual
            row["recovery_time"]=readiness_mean(E,fail)
            if fail==.5:
                formula=(E+1)*(E+2)
            else:
                formula=1+E/(1-2*fail)+fail/(1-fail)-fail**2/((1-fail)*(1-2*fail)**2)*(1-(fail/(1-fail))**E)
            assert abs(row["recovery_time"]-formula)<1e-7
            checks.append(row)
    p=(1+.9*.8**2)/2
    q=.5*sum(min(binom.pmf(k,32,p),binom.pmf(k,32,.5)) for k in range(33))
    sample,*_=solve(1,.2,q=q)
    ideal,*_=solve(1,.2,N=10**12,q=q)
    fixed,*_=solve(1,.2,q=.5)
    # Same availability, different temporal arrangement of ready states.
    # iid readiness versus persistent readiness, both with stationary ready=.5.
    correlations=[]
    for stay in [.5,.9]:
        P=np.array([[stay,1-stay],[1-stay,stay]])
        pi=np.array([.5,.5]);ready=np.array([0.,1.])
        s=sample["s"];D=.9*(1-.4*s*ready);B=.9*.4*s*.8*ready
        v=np.linalg.solve(np.eye(2)-P.T@np.diag(D),P.T@(B*pi))
        correlations.append(dict(stay=stay,availability=.5,polarization=float(v.sum())))
    assert abs(correlations[0]["polarization"]-correlations[1]["polarization"])>.01
    credit=[credit_check(M) for M in (1,2,3)]
    payload=dict(status="PASS",sample=sample,unlearned=fixed,ideal_actuator=ideal,
                 same_availability_different_history=correlations,grid=checks,
                 corrected_credit_absorption=credit,
                 scope="Finite stochastic laws and exact full joint kernel; no microscopic repair heat, JT or autonomous total stress verification.")
    Path(__file__).with_name("joint_maintenance_output.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))
if __name__=="__main__":main()
