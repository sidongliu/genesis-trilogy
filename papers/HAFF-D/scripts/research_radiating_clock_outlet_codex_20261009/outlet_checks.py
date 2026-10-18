"""Local fermion outlet: exact energy transport, thermal reduced channel, priced clock."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import eigh_tridiagonal,expm
from scipy.special import jv
from scipy.stats import binom
HERE=Path(__file__).resolve().parent
gap=.1;hop=.01;beta=np.log(9)/gap;count=256
evals,vec=eigh_tridiagonal(np.full(count+1,gap),np.full(count,hop))
bl,bv=eigh_tridiagonal(np.full(count,gap),np.full(count-1,hop))
nb=(bv*(1/(1+np.exp(beta*bl))))@bv.T
rho0=np.zeros((count+1,count+1));rho0[0,0]=.1;rho0[1:,1:]=nb
rows=[]
for gt in [1.,1.9158529851,5.,10.,15.,20.]:
    t=gt/hop;U=(vec*np.exp(-1j*evals*t))@vec.T
    wave=U[:,0];alpha=wave[0]
    predicted=np.exp(-1j*gap*t)*jv(1,2*gt)/gt
    cov=U@rho0@U.conj().T
    eprofile=.046*abs(wave)**2
    interactions=2*hop*np.real(wave[:-1].conj()*wave[1:])
    assert abs(alpha-predicted)<2e-13
    assert np.max(abs(interactions))<1e-14
    assert abs(eprofile.sum()-.046)<1e-13
    rows.append(dict(time=t,hop_time=gt,alpha_abs=abs(alpha),survival=abs(alpha)**2,
        reset_population=cov[0,0].real,thermal_target=.1,
        old_reference_channel_bound=min(1.,2*abs(alpha)+2*abs(cov[0,0].real-.1)),
        stronger_old_core_reference_bound=min(1.,abs(alpha)**2+abs(alpha)/2+abs(cov[0,0].real-.1)),
        heat_in_leads=float(eprofile[1:].sum()),heat_beyond_site4=float(eprofile[5:].sum()),
        heat_beyond_site16=float(eprofile[17:].sum()),
        interaction_excess_residual=float(np.max(abs(interactions)))))

# The energy-excess theorem is independent of the thermal covariance.
h=np.diag(np.full(count+1,gap))+np.diag(np.full(count,hop),1)+np.diag(np.full(count,hop),-1)
assert evals.min()>0
background=float(np.trace(nb).real*gap)

# A passive exchange is not an all-reference product reset: the incoming
# occupied mode supplies a conditional phase. This must not be called SWAP.
X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]],complex)
Hxy=(np.kron(X,X)+np.kron(Y,Y))/2
iswap=expm(-1j*np.pi*Hxy/2)
plus=np.array([1,1])/np.sqrt(2);tau=np.diag([.9,.1])
joint=iswap@np.kron(np.outer(plus,plus),tau)@iswap.conj().T
joint4=joint.reshape(2,2,2,2)
port=np.trace(joint4,axis1=1,axis2=3)
rest=np.trace(joint4,axis1=0,axis2=2)
distance=float(np.sum(abs(np.linalg.eigvalsh(joint-np.kron(port,rest))))/2)
assert np.linalg.norm(port-tau)<1e-12 and distance>.01

# Autonomous integration: outlet is on at all times, early disturbance and
# incomplete-clock tail priced. No externally timed force is implemented.
m=10**10;r=10;mu=128.;J=.001;g_total=2*hop
p0=mu/m;t0=np.arcsin(np.sqrt(p0))/J;T=np.pi/(2*J)
tail=np.exp(-mu+r+r*np.log(mu/r))
edges=J*sum(np.sqrt(j*(m-j+1)) for j in range(1,r+1))
bound=g_total*t0+2*np.sqrt(tail)+4*edges*(T-t0)*np.sqrt(tail)
clock=dict(states=m+1,mean_history_energy=J*m,positive_outlet_shift=g_total,
    completion_cut=t0,arrival=T,tail_Chernoff=tail,joint_integration_bound=bound,
    scaling='Sufficient finite family; clock size/energy grows. This does not establish efficient or infinite operation.')
result=dict(gap=gap,hop=hop,beta=beta,sites_per_lead=count,background_energy_per_lead=background,
    minimum_single_particle_energy=float(evals.min()),rows=rows,
    passive_exchange_joint_correlation=distance,
    passive_exchange_warning='Initial bath is independent of joint cell/old-core refs. Product replacement excludes the retained lead and its purification.',
    autonomous_clock_certificate=clock,
    scope='Spatial nearest-neighbor lattice regulator. No recoil, null-CFT stress or gravitational hardware identified with this lead.')
(HERE/'OUTLET.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
