"""Same-root finite-grid/Fock diagnostics, not a continuum interval certificate."""
from pathlib import Path
import json
import math
import numpy as np
from scipy.linalg import eigh
from scipy.special import zeta, factorial
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent
assert not (HERE/'FREEZE.sha256').exists()
rng=np.random.default_rng(20261011)
Lbox=10.0
T=1.2
s=.5
mu=.5
Am=np.array([[1.,-1.],[-1.,2.]])
alpha=eigh(Am,eigvals_only=True)[0]
m=alpha-s*mu**2
Mmax=eigh(Am,eigvals_only=True)[-1]+s**2*mu**2
Amax=.1
Cg=2+2*Amax**2/m
Vmax=2*Amax**2+Mmax
cminus=np.pi/(3*Lbox*np.sqrt(Cg))
cplus=np.sqrt(2*np.pi**2/Lbox**2+Vmax)
H2=10/(np.sqrt(3)*T**2)
kbound=H2/(2*cminus**2)*np.sqrt(zeta(3)-zeta(4))
nubound_sq=H2**2*cplus/(8*cminus**4)*(zeta(2)-zeta(3))
Lambda=1.0
qnode,qweight=leggauss(180)
time=T*qnode
weights=qweight*(15/16)*(1-qnode**2)**2
assert abs(weights.sum()-1)<1e-13

def transform(freq):
    return np.tensordot(weights,np.exp(1j*time.reshape((-1,)+(1,)*freq.ndim)*freq),axes=(0,0))

def material(n):
    dx=Lbox/(n+1)
    x=-Lbox/2+dx*np.arange(1,n+1)
    edges=-Lbox/2+dx*(np.arange(n+1)+.5)
    D=np.zeros((n+1,n))
    J=np.zeros_like(D)
    for i in range(n+1):
        if i<n:
            D[i,i]=1/dx
            J[i,i]=.5
        if i>0:
            D[i,i-1]=-1/dx
            J[i,i-1]=.5
    ae=np.zeros_like(edges)
    inside=abs(edges)<2
    ae[inside]=Amax*np.exp(1-1/(1-(edges[inside]/2)**2))
    mass=np.zeros((2*n,3*n))
    for j,xx in enumerate(x):
        M=Am+(s*s*mu*mu-s*(s+1)*mu*mu/np.cosh(mu*xx)**2)*np.eye(2)
        vals,vec=eigh(M)
        root=(vec*np.sqrt(vals))@vec.T
        mass[np.ix_([j,n+j],[n+j,2*n+j])]=root
    spatial=np.block([[D,np.diag(ae)@J,np.zeros_like(D)],
                      [np.zeros_like(D),D,np.zeros_like(D)],
                      [np.zeros_like(D),np.zeros_like(D),D]])
    spatial=np.vstack([spatial,mass])
    K=spatial.T@spatial
    ev,em=eigh(K)
    omega=np.sqrt(ev)
    v=np.vstack([-1j*em*np.sqrt(omega/2),spatial@em/np.sqrt(2*omega)])
    assert np.linalg.norm(v.conj().T@v-np.diag(omega))<1e-10
    gn=np.exp(-((x-.8)/1.4)**2)
    ge=np.exp(-((edges-.8)/1.4)**2)
    Gdiag=np.concatenate([np.tile(gn,3),np.tile(ge,3),np.tile(gn,2)])
    A0=v.conj().T@(Gdiag[:,None]*v)
    b0=.5*v.T@(Gdiag[:,None]*v)
    A=A0*transform(omega[:,None]-omega[None,:])
    b=b0*transform(-(omega[:,None]+omega[None,:]))
    kap=np.sqrt(np.sum(abs(b)**2/(omega[:,None]*omega[None,:])))
    nu=np.sqrt(np.sum(abs(b)**2/omega[:,None]))
    rel=np.max(abs(eigh(A/np.sqrt(omega[:,None]*omega[None,:]),eigvals_only=True)))
    assert rel<=1+1e-10 and kap<=kbound and nu**2<=nubound_sq
    outside=(edges>2.5)&(edges<4.5)
    vn=(J@v[:n]-v[3*n:3*n+n+1])*np.sqrt(outside[:,None]/2)
    An=(vn.conj().T@vn)*transform(omega[:,None]-omega[None,:])
    bn=(.5*vn.T@vn)*transform(-(omega[:,None]+omega[None,:]))
    nrel=np.max(abs(eigh(An/np.sqrt(omega[:,None]*omega[None,:]),eigvals_only=True)))
    nkap=np.sqrt(np.sum(abs(bn)**2/(omega[:,None]*omega[None,:])))
    nnu=np.sqrt(np.sum(abs(bn)**2/omega[:,None]))
    assert nrel<=1+1e-10 and nkap<=kbound and nnu**2<=nubound_sq
    beta=.7
    nb=1/np.expm1(beta*omega)
    mean=float(np.sum(omega*nb))
    var=float(np.sum(omega**2*nb*(nb+1)))
    qb=np.exp(-beta*cminus)
    mean_bound=cplus*qb/(1-qb)**3
    var_bound=cplus**2*qb*(1+qb)/(1-qb)**5
    assert mean<=mean_bound and var<=var_bound
    return omega,A,b,A0,b0,dict(grid=n,modes=3*n,min_frequency=float(omega[0]),
        number_relative_norm=float(rel),kappa=float(kap),nu=float(nu),
        actual_exterior_null=dict(number_relative_norm=float(nrel),kappa=float(nkap),nu=float(nnu),contact_support='|x|<2; readout 2.5<x<4.5; same full K'),
        full_mode_Gibbs=dict(beta=beta,mean_energy=mean,variance=var,mean_bound=float(mean_bound),variance_bound=float(var_bound)),
        diagnostic_spectral_lower_ratio=float(np.min(omega/(cminus*np.arange(1,3*n+1)))))

grids=[]
for n in [14,24,36]:
    omega,A,b,A0,b0,row=material(n)
    grids.append(row)

def kron_all(items):
    out=np.array([[1.]])
    for a in items:
        out=np.kron(out,a)
    return out

nm=3
nf=6
omega,A,b,A0,b0,_=material(14)
om=omega[:nm]
AA=A[:nm,:nm]
bb=b[:nm,:nm]
aa=np.diag(np.sqrt(np.arange(1,nf)),1)
ops=[kron_all([aa if i==j else np.eye(nf) for j in range(nm)]) for i in range(nm)]
H=sum(om[i]*(op.T@op) for i,op in enumerate(ops))
hdiag=np.diag(H)

def observable(anum,pair):
    out=np.zeros_like(H,dtype=complex)
    for i in range(nm):
        for j in range(nm):
            out+=anum[i,j]*(ops[i].T@ops[j])
            out+=pair[i,j]*(ops[i]@ops[j])
            out+=np.conj(pair[i,j])*(ops[j].T@ops[i].T)
    return out

O=observable(AA,bb)
O0=observable(A0[:nm,:nm],b0[:nm,:nm])
Ot=np.zeros_like(O)
for t,w in zip(time,weights):
    phase=np.exp(1j*hdiag*t)
    Ot+=w*phase[:,None]*O0*phase.conj()[None,:]
representation_error=float(np.linalg.norm(O-Ot))
assert representation_error<1e-10
kap=np.sqrt(np.sum(abs(bb)**2/(om[:,None]*om[None,:])))
nu=np.sqrt(np.sum(abs(bb)**2/om[:,None]))
anum=float(np.max(abs(eigh(AA/np.sqrt(om[:,None]*om[None,:]),eigvals_only=True))))
cert=anum+2*kap+nu/np.sqrt(Lambda)
actual_form_norm=float(np.max(abs(eigh(O/np.sqrt((hdiag[:,None]+Lambda)*(hdiag[None,:]+Lambda)),eigvals_only=True))))
assert actual_form_norm<=cert+1e-10

max_ratio=0.
for _ in range(100):
    psi=rng.normal(size=len(H))+1j*rng.normal(size=len(H))
    psi*=np.exp(-.7*hdiag)
    psi/=np.linalg.norm(psi)
    phi=psi+.02*(rng.normal(size=len(H))+1j*rng.normal(size=len(H)))*np.exp(-.5*hdiag)
    phi/=np.linalg.norm(phi)
    delta=psi-phi
    e=np.linalg.norm(delta)
    gH=np.linalg.norm(H@delta)
    rhs=cert*np.sqrt(Lambda*e*e+e*gH)*(np.sqrt(Lambda+np.linalg.norm(H@psi))+np.sqrt(Lambda+np.linalg.norm(H@phi)))
    lhs=abs(np.vdot(psi,O@psi)-np.vdot(phi,O@phi))
    max_ratio=max(max_ratio,float(lhs/rhs))
    assert lhs<=rhs+1e-12

pair_examples=[]
pair_index=int(np.argmax(abs(np.diag(bb))))
bi=bb[pair_index,pair_index]
assert abs(bi)>1e-8
for eps in [1e-2,1e-3,1e-4]:
    phase=np.exp(-1j*np.angle(bi))
    source=(2*np.sqrt(2)*eps*abs(bi)+2*eps**2*AA[pair_index,pair_index].real)/(1+eps**2)
    energy=2*om[pair_index]*eps**2/(1+eps**2)
    occupation=[0]*nm
    occupation[pair_index]=2
    ii=np.ravel_multi_index(tuple(occupation),(nf,)*nm)
    state=np.zeros(len(H),dtype=complex)
    state[0]=1
    state[ii]=eps*phase
    state/=np.linalg.norm(state)
    assert abs(np.vdot(state,O@state).real-source)<1e-12
    assert abs(np.vdot(state,H@state).real-energy)<1e-12
    pair_examples.append(dict(amplitude=eps,source=float(source),mean_energy=float(energy),source_over_energy=float(source/energy)))

old=np.zeros((len(H),2),dtype=complex)
old[0,0]=1
old[nf**(nm-1),1]=.6
old/=np.linalg.norm(old)
actual=old.copy()
actual[nf**(nm-1),0]+=.03
actual/=np.linalg.norm(actual)
delta=actual-old
eold=np.linalg.norm(delta)
gold=np.linalg.norm(H@delta)
reference_source=float(abs(np.vdot(actual,O@actual)-np.vdot(old,O@old)))
reference_bound=float(cert*np.sqrt(Lambda*eold**2+eold*gold)*(np.sqrt(Lambda+np.linalg.norm(H@actual))+np.sqrt(Lambda+np.linalg.norm(H@old))))
assert reference_source<=reference_bound

def coherent(z,n):
    return np.exp(-abs(z)**2/2)*z**np.arange(n)/np.sqrt(factorial(np.arange(n)))
oz=np.array([.12+.04j,-.07+.1j])
ow=np.array([.15-.01j,-.05+.08j])
freq=np.array([.7,1.2])
nco=16
cz=np.kron(coherent(oz[0],nco),coherent(oz[1],nco))
cw=np.kron(coherent(ow[0],nco),coherent(ow[1],nco))
cw*=np.exp(-1j*np.angle(np.vdot(cz,cw)))
levels=(freq[0]*np.arange(nco)[:,None]+freq[1]*np.arange(nco)[None,:]).ravel()
direct=float(np.vdot(cz-cw,(levels+Lambda)*(cz-cw)).real)
ez=float(np.sum(freq*abs(oz)**2))
ew=float(np.sum(freq*abs(ow)**2))
de=float(np.sum(freq*abs(oz-ow)**2))
overlap=float(np.exp(-np.sum(abs(oz-ow)**2)/2))
closed=overlap*de+(1-overlap)*(ez+ew+2*Lambda)
assert abs(direct-closed)<1e-13

result=dict(scope='Same informed root; full finite-grid mode tower and truncated Fock diagnostics, not real-line or independent-platform certification.',
    temporal_test='compact quartic C1 in W^{2,1}, H2=10/(sqrt(3)T²); integration-by-parts estimate valid; smooth C-infinity is a sufficient theorem subclass.',
    constants=dict(cminus=float(cminus),cplus=float(cplus),H2=float(H2),kappa_upper=float(kbound),nu_upper=float(np.sqrt(nubound_sq)),L=Lbox,T=T),
    full_grid_modes=grids,
    fock=dict(modes=nm,levels_per_mode=nf,dimension=len(H),time_integral_vs_mode_kernel_residual=representation_error,
        actual_relative_form_norm=actual_form_norm,source_certificate=float(cert),graph_error_trials=100,worst_source_error_to_bound_ratio=max_ratio),
    two_particle_counterexample=pair_examples,
    trace_only_counterexample=[dict(n=n,trace_distance=n**(-.5),energy_change=float(np.sqrt(n))) for n in [100,10000,1000000]],
    coherent_identity=dict(direct=direct,closed=float(closed),residual=float(abs(direct-closed))),
    retained_reference=dict(state='Explicit entangled field/old-qubit purification; no reset or product substitution.',source_difference=reference_source,bound=reference_bound),
    constraints='Same finite Dirichlet K, vacuum subtraction and output readout evolution; no uniform infinite-volume/JT/full nonlinear material or complete autonomous apparatus stress guarantee.')
(HERE/'STRESS_CHECK.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
