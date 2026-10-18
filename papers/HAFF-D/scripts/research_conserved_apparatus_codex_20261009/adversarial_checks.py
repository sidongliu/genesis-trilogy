"""Alternate finite representations and adversarial scope checks, root self-review."""
from pathlib import Path
import json
import numpy as np
from fractions import Fraction as F
from scipy.linalg import expm
from scipy.stats import binom

HERE=Path(__file__).resolve().parent
rng=np.random.default_rng(202610093)
def haar(n):
    x=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    q,r=np.linalg.qr(x)
    return q*np.diag(r)/np.abs(np.diag(r))
def lift(U,charges,K):
    d=len(charges); nb=K+1; out=np.eye(d*nb,dtype=complex)
    for e in range(max(charges),K+1):
        ix=np.array([a*nb+e-charges[a] for a in range(d)])
        out[np.ix_(ix,ix)]=U
    return out
def sine(K,Q,L):
    b=np.zeros(K+1); b[Q:Q+L]=np.sqrt(2/(L+1))*np.sin(np.pi*np.arange(1,L+1)/(L+1))
    return b

charges=np.array([0,1,3]); Q=3; L=17; K=2*Q+L-1
u,w=haar(3),haar(3)
vu,vw,vuw=lift(u,charges,K),lift(w,charges,K),lift(u@w,charges,K)
energy=(charges[:,None]+np.arange(K+1)).reshape(-1)
beta=sine(K,Q,L)
# Data entangled with retained reference, separate from the battery.
dr=haar(9)[:,0].reshape(3,3)
initial=np.einsum('ar,b->abr',dr,beta).reshape(3*(K+1),3)
actual=vuw@initial
ideal=np.einsum('ar,b->abr',(u@w)@dr,beta).reshape(3*(K+1),3)
distance=np.sqrt(max(0.,1-abs(np.vdot(ideal,actual))**2))
battery=dict(composition=float(np.linalg.norm(vu@vw-vuw)),
    unitarity=float(np.linalg.norm(vu.conj().T@vu-np.eye(len(vu)))),
    energy_commutator=float(np.linalg.norm((energy[:,None]-energy[None,:])*vu)),
    entangled_joint_distance=distance,bound=2*Q*2*np.sin(np.pi/(2*(L+1))))
assert max(battery[x] for x in ['composition','unitarity','energy_commutator'])<1e-12
assert distance<=battery['bound']

# Exact Gibbs replacement with an arbitrary joint input, not a reduced-channel test.
tau=np.diag([.9,.1]); rho=haar(8)[:,0]; rho=np.outer(rho,rho.conj())
old=np.kron(rho,tau).reshape([2]*8)
# tensor ordering S,R,B,F; swap S,F on both matrix halves
swapped=old.transpose(3,1,2,0,7,5,6,4).reshape(16,16)
# new S must factor with every retained register, including old S now in F.
rest=np.trace(swapped.reshape(2,8,2,8),axis1=0,axis2=2)
swap_residual=float(np.linalg.norm(swapped-np.kron(tau,rest)))
assert swap_residual<1e-12

# Direct clock exponential versus binomial distribution, including padding target.
m=20;r=4;lam=.4;j=lam/m
hc=np.diag([j*np.sqrt(k*(m-k+1)) for k in range(1,m+1)],1)
hc=hc+hc.T+lam*np.eye(m+1)
T=np.pi/(2*j)
clock=[]
for t in [T/2,T*.83,T,1.5*T]:
    state=expm(-1j*t*hc)[:,0]
    p=np.sin(j*t)**2
    pred=binom.pmf(np.arange(m+1),m,p)
    incomplete=float(np.sum(abs(state[:r])**2))
    completed=state.copy(); completed[:r]=0; completed/=np.linalg.norm(completed)
    # Direct rank-two trace norm avoids cancellation at perfect arrival.
    difference=np.outer(state,state.conj())-np.outer(completed,completed.conj())
    jointdist=float(np.sum(abs(np.linalg.eigvalsh(difference)))/2)
    clock.append(dict(time=t,distribution_residual=float(np.max(abs(abs(state)**2-pred))),
        incomplete=incomplete,conditioned_tail_distance=jointdist,
        sqrt_incomplete=np.sqrt(incomplete)))
    assert clock[-1]['distribution_residual']<1e-12
    assert abs(jointdist-np.sqrt(incomplete))<3e-8

# Actual finite recoil unitary on a fixed-total-momentum sector. This is not
# a spatially local field coupling or a continuous thermal outlet.
M=10.;gap=.1;q=gap-gap*gap/(2*M);mf=M-gap
# |g,0>, |e,0>, |g,1>, |e,1>; wall momentum is -n*q in every basis vector.
h=np.diag([mf,M,np.sqrt(mf*mf+q*q)+q,np.sqrt(M*M+q*q)+q])
R=np.eye(4,dtype=complex); R[1,1]=R[2,2]=0; R[1,2]=R[2,1]=1
momentum=np.diag([0,0,-q,-q]);fieldmomentum=np.diag([0,0,q,q])
comm=float(np.linalg.norm(h@R-R@h))
assert comm<1e-12
assert np.linalg.norm((momentum+fieldmomentum)@R-R@(momentum+fieldmomentum))==0
# A clock-conditioned resonant edge supplies the emission without a timed switch.
j=.02;lam=j
H=np.block([[h+lam*np.eye(4),j*R],[j*R,h+lam*np.eye(4)]])
initial=np.zeros(8,dtype=complex); initial[1]=1
arrival=np.pi/(2*j); final=expm(-1j*H*arrival)@initial
assert np.linalg.eigvalsh(H).min()>0
assert abs(final[6])>1-1e-12
recoil=dict(initial_rest_mass=M,final_rest_mass=mf,internal_gap=gap,
    photon_energy=q,kinetic_energy=gap-q,energy_commutator=comm,
    final_photon_probability=float(abs(final[6])**2),
    final_wall_momentum=-q,total_energy=float(h[1,1]),
    scope='Finite resonant momentum-sector unitary plus autonomous edge; no local outgoing packet, entropy transport, gravity-state solution or scattering limit inferred.')

support=json.loads((HERE/'SUPPORT.json').read_text())['reference']
core=json.loads((HERE/'CORE.json').read_text())
body=[F(1,2),F(1,2)]; outputs=[]
for flip in [F(3,4),F(1,1)]:
    conditional=[F(1,10),F(1,10)+F(4,5)*flip]
    outputs.append(sum(body[z]*conditional[z] for z in range(2)))
    body=[body[0]*(1-conditional[0])+body[1]*conditional[1],
          body[0]*conditional[0]+body[1]*(1-conditional[1])]
net_heat=(sum(outputs)-F(1,5))/10
assert outputs==[F(2,5),F(13,50)] and net_heat==F(23,500)
for circuit in core['circuits']:
    assert max(abs(circuit['output_excitation'][i]-float(outputs[i])) for i in range(2))<1e-12
fit=[]
for circuit in core['circuits']:
    mean=circuit['bare_energy_initial']+circuit['clock_energy_mean']
    rest=support['material_offset']-mean
    assert rest>0
    fit.append(dict(L=circuit['L'],closed_core_mean_mass=mean,material_rest_mass=rest,
        positive_potential='stiffness*(Phi-Phistar)^2/2',reference_total_mass=10.,
        scope='Mean semiclassical support with all retained output cells and clock-gate block still inside.'))

result=dict(general_lift=battery,all_reference_Gibbs_swap=swap_residual,
    actual_read=dict(first_conditional_probabilities=[.1,.7],output_exact=[str(x) for x in outputs],
        body_final_exact=[str(x) for x in body],net_heat_exact=str(net_heat),
        rejected_prototype='X_S Z_Q followed by Z_S read gave the same probabilities for Q=0 and Q=1; replaced by X_S P_Q before freeze.'),
    clock_direct=clock,regulated_recoil_unitary=recoil,mean_support_core_fit=fit,
    provenance='Different finite representations written by root; informed self-review, not independent-model certification.')
(HERE/'ADVERSARIAL.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
