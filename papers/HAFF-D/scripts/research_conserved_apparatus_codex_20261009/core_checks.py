"""Finite battery, constant-gap sensor, same thermal contact and autonomous clock.

All matrices include output ports and a held body/reference. A spin-cell output
is not being identified with a continuous chiral KMS exhaust.
"""
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply
from scipy.linalg import expm
from scipy.stats import binom

HERE=Path(__file__).resolve().parent
ND=128
bits=np.array([[(a>>(6-j))&1 for j in range(7)] for a in range(ND)])
charges=bits[:,[0,2,3,4]].sum(axis=1)
Q=int(charges.max())
delta=.1
thermal=.1
beta=np.log((1-thermal)/thermal)/delta
Lambda=.4

def permutation(fn):
    targets=[]
    for a in range(ND):
        b=fn(bits[a].copy())
        targets.append(sum(int(b[j])<<(6-j) for j in range(7)))
    return sparse.csr_matrix((np.ones(ND), (targets,np.arange(ND))),shape=(ND,ND))

def cphase(port):
    return sparse.diags((-1.)**(bits[:,0]*bits[:,port]),format='csr')

def cflip():
    def fn(b):
        b[1]^=b[0]
        return b
    return permutation(fn)

def swap(a,b):
    def fn(z):
        z[a],z[b]=z[b],z[a]
        return z
    return permutation(fn)

def sense(theta):
    def fn(b):
        b[0]^=1
        return b
    # A real body read: rotate only in Q=1. The earlier X_S Z_Q
    # prototype gave identical Z_S laws for both body values.
    project=sparse.diags(bits[:,1].astype(float),format='csr')
    x=permutation(fn)@project
    return sparse.eye(ND,format='csr')+(np.cos(theta)-1)*project-1j*np.sin(theta)*x

targets=[sense(np.pi/3),cphase(5),cflip(),swap(0,2),swap(2,3),
         sense(np.pi/2),cphase(6),cflip(),swap(0,2),swap(2,4)]

def lift(U, K):
    """Direct sum of U in complete bare-energy sectors, identity elsewhere."""
    NB=K+1
    u=U.tocoo()
    row=[]; col=[]; vals=[]
    for total in range(Q,K+1):
        row.extend((u.row*NB+total-charges[u.row]).tolist())
        col.extend((u.col*NB+total-charges[u.col]).tolist())
        vals.extend(u.data.tolist())
    a,n=np.indices((ND,NB))
    partial=(charges[a]+n<Q)|(charges[a]+n>K)
    p=(a*NB+n)[partial]
    row.extend(p.tolist()); col.extend(p.tolist()); vals.extend(np.ones(len(p)).tolist())
    return sparse.csr_matrix((vals,(row,col)),shape=(ND*NB,ND*NB))

def ensemble(L):
    K=2*Q+L-1; NB=K+1
    battery=np.zeros(NB)
    battery[Q:Q+L]=np.sqrt(2/(L+1))*np.sin(np.pi*np.arange(1,L+1)/(L+1))
    # S, contact port F, two spatial output cells, two real Gibbs dephasing bits.
    thermal_axes=[0,2,3,4,5,6]
    psi=np.zeros((ND*NB,2*64),complex)
    for code in range(64):
        b=np.zeros(7,dtype=int); prob=1.
        for j,axis in enumerate(thermal_axes):
            b[axis]=(code>>(5-j))&1
            p=.5 if axis in [5,6] else thermal
            prob*=p if b[axis] else 1-p
        # Held body entangled with a retained reference, never re-prepared.
        for z in [0,1]:
            b[1]=z
            a=sum(int(b[j])<<(6-j) for j in range(7))
            psi[a*NB:(a+1)*NB,z*64+code]=np.sqrt(prob/2)*battery
    return psi,battery,K

def marginal(psi,NB,axes):
    shape=[2]*7+[NB,2,64]
    arr=psi.reshape(ND,NB,2,64).reshape(shape)
    rest=[j for j in range(len(shape)) if j not in axes]
    x=arr.transpose(axes+rest).reshape(int(np.prod([shape[j] for j in axes])),-1)
    return x@x.conj().T

def entropy(rho):
    val=np.linalg.eigvalsh((rho+rho.conj().T)/2)
    val=val[val>1e-14]
    return float(-np.dot(val,np.log(val)))

def expectation(psi,diag):
    return float(np.sum(np.abs(psi)**2*diag[:,None]))

results=[]
saved=None
for L in [15,31,127]:
    psi,battery,K=ensemble(L); NB=K+1
    psi0=psi.copy(); ideal=psi.copy()
    energy=delta*(charges[:,None]+np.arange(NB)).reshape(-1)
    vb=[]; stage=[]; residuals=[]
    for j,U in enumerate(targets):
        V=lift(U,K); vb.append(V)
        unit=V.conj().T@V-sparse.eye(ND*NB,format='csr')
        residuals.append(float(np.max(np.abs(unit.data))) if unit.nnz else 0.)
        comm=V.tocoo()
        assert np.max(np.abs((energy[comm.row]-energy[comm.col])*comm.data))<1e-14
        psi=V@psi
        ideal=(sparse.kron(U,sparse.eye(NB),format='csr')@ideal)
        stage.append(dict(stage=j+1,sensor_excitation=float(marginal(psi,NB,[0])[1,1].real),
                          bare_energy=expectation(psi,energy),
                          body_reference_bell_fidelity=float(np.vdot(
                              np.array([1,0,0,1])/np.sqrt(2),
                              marginal(psi,NB,[1,8])@ (np.array([1,0,0,1])/np.sqrt(2))).real)))
    eout=marginal(psi,NB,[3,4])
    bmean=expectation(psi,np.tile(np.arange(NB),ND))
    inmean=float(np.dot(np.arange(NB),battery**2))
    ef=[float(marginal(psi,NB,[axis])[1,1].real) for axis in [3,4]]
    heat=delta*(sum(ef)-2*thermal)
    init_entropy=2*entropy(np.diag([1-thermal,thermal]))
    logtau=np.log(np.array([(1-thermal)**2,(1-thermal)*thermal,
                           thermal*(1-thermal),thermal**2]))
    D=-entropy(eout)-float(np.dot(np.diag(eout).real,logtau))
    overlap=np.vdot(ideal,psi)
    pure_bound=np.sqrt(max(0.,1-abs(overlap)**2))
    sine_bound=(np.sin(np.pi/3)+np.sin(np.pi/2))*2*np.sin(np.pi/(2*(L+1)))
    record=dict(battery_levels=NB,L=L,guard=Q,delta=delta,beta=beta,
        battery_energy_initial=delta*inmean,battery_energy_final=delta*bmean,
        heat=heat,energy_balance_residual=delta*(inmean-bmean)-heat,
        bare_energy_initial=expectation(psi0,energy),
        bare_energy_final=expectation(psi,energy),
        total_bare_energy_cutoff=delta*(K+Q),clock_energy_mean=Lambda,
        clock_spectrum_max=2*Lambda,total_H_cutoff=delta*(K+Q)+2*Lambda,
        output_excitation=ef,output_entropy=entropy(eout),
        output_entropy_change=entropy(eout)-init_entropy,output_relative_entropy=D,
        heat_entropy_residual=beta*heat-(entropy(eout)-init_entropy+D),
        purified_joint_distance_bound=pure_bound,battery_sine_bound=sine_bound,
        generic_total_unitary_bound=2*Q*2*np.sin(np.pi/(2*(L+1))),
        unitarity_residual=max(residuals),stages=stage)
    assert abs(record['energy_balance_residual'])<1e-12
    assert abs(record['heat_entropy_residual'])<1e-12
    assert pure_bound<=sine_bound+1e-12
    assert np.allclose(marginal(psi,NB,[0]),np.diag([1-thermal,thermal]))
    assert np.allclose(marginal(psi,NB,[2]),np.diag([1-thermal,thermal]))
    results.append(record)
    if L==15: saved=(vb,energy,K,psi0,psi)

# Full time-independent Hamiltonian: a different path from prefix application.
vb,energy,K,initial,final=saved
d=len(energy); m=len(vb); J=Lambda/m
blocks=[]
for j in range(m+1):
    row=[]
    for k in range(m+1):
        if j==k: row.append(sparse.diags(energy+Lambda,format='csr'))
        elif j==k+1: row.append(J*np.sqrt(j*(m-j+1))*vb[k])
        elif k==j+1: row.append(J*np.sqrt(k*(m-k+1))*vb[j].conj().T)
        else: row.append(None)
    blocks.append(row)
H=sparse.bmat(blocks,format='csr')
hermitian=H-H.conj().T
assert not hermitian.nnz or np.max(np.abs(hermitian.data))<1e-13
state=np.zeros((m+1)*d,complex)
# One pure conditional member, rather than a fictitious fresh-channel product.
col=initial[:,0]; col=col/np.linalg.norm(col)
state[:d]=col
T=np.pi/(2*J)
actual=expm_multiply(-1j*T*H,state)
target=np.zeros_like(actual)
target[-d:]=((-1j)**m)*np.exp(-1j*Lambda*T)*np.exp(-1j*energy*T)*(final[:,0]/np.linalg.norm(final[:,0]))
autonomous=dict(dimension=H.shape[0],active_gates=m,J=J,arrival=T,
    operator_state_residual=float(np.linalg.norm(actual-target)),
    bare_energy_conserved_commutator='exact from all lifted edges',
    positive_H='E_bare plus a unitarily dressed chain with spectrum [0,2 Lambda]',
    final_norm=float(np.linalg.norm(actual)),
    total_energy_before=float(np.vdot(state,H@state).real),
    total_energy_after=float(np.vdot(actual,H@actual).real))
assert autonomous['operator_state_residual']<1e-10

# Idle-padding: completion probability, not permanent halt or free clock size.
padding=[]
for padded in [32,64,128]:
    j=Lambda/padded
    arrival=np.pi/(2*j)
    incomplete=float(binom.cdf(m-1,padded,.5))
    padding.append(dict(clock_dimension=padded+1,active_gates=m,
        clock_energy_mean=Lambda,clock_energy_max=2*Lambda,
        arrival=arrival,use_window=[arrival/2,3*arrival/2],
        worst_incomplete_probability=incomplete,joint_clock_error_bound=np.sqrt(incomplete)))

out=dict(protocol='Two constant-gap reads/commands/resets through one contact F; physical Gibbs spin output cells E1/E2 and two zero-gap dephasing cells; all ports retained.',
    circuits=results,autonomous=autonomous,idle_padding=padding,
    scope='Finite guarded battery and spatially labeled spin-cell interface. Continuous waveguide transport, local covariant emission, source norms outside the regulator and sharp fixed-capacity KMS exhaust are not inferred.')
(HERE/'CORE.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(circuits=[{k:x[k] for k in ['L','heat','energy_balance_residual','purified_joint_distance_bound','battery_sine_bound','total_H_cutoff']} for x in results],
    autonomous=autonomous,idle_padding=padding),indent=2))
