"""Always-on finite physical actuator and conditional mechanical preparation.

Two three-level oscillators are a positive regulator, not a continuum current.
Full old record reference retained. No hidden timed switch after t0.
"""
from pathlib import Path
import json, math
import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix,eye,kron,lil_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.stats import binom
HERE=Path(__file__).resolve().parent

def calc():
    n=3;a=np.zeros((n,n),complex)
    for j in range(1,n):a[j-1,j]=math.sqrt(j)
    x=(a+a.T.conj())/math.sqrt(2);p=(a-a.T.conj())/(1j*math.sqrt(2))
    xA=np.kron(x,np.eye(n));pA=np.kron(p,np.eye(n))
    xB=np.kron(np.eye(n),x);pB=np.kron(np.eye(n),p)
    # Completed squares retained, including their coupling counterterm.
    osc=pA@pA/20+.2*xA@xA/2+pB@pB/2+.7**2*(xB-.12*xA)@(xB-.12*xA)/2
    assert np.linalg.eigvalsh(osc).min()>0
    phys=np.kron(np.eye(2),osc);d=len(phys);ecut=np.linalg.eigvalsh(phys).max()
    G=np.zeros((d,d),complex);G[:9,:9]=np.eye(9);G[9:,9:]=expm(-1j*.8*pA)
    assert np.max(abs(G.conj().T@G-np.eye(d)))<1e-13
    m=32;jc=30.;T=math.pi/(2*jc);t0=.03;Lambda=jc*m
    hist=lil_matrix(((m+1)*d,(m+1)*d),dtype=complex)
    clock=np.zeros((m+1,m+1))
    for j in range(1,m+1):
        gate=G if j==1 else np.eye(d);val=jc*math.sqrt(j*(m-j+1))
        hist[j*d:(j+1)*d,(j-1)*d:j*d]=val*gate
        hist[(j-1)*d:j*d,j*d:(j+1)*d]=val*gate.conj().T
        clock[j,j-1]=clock[j-1,j]=val
    Hhist=hist.tocsr()+Lambda*eye((m+1)*d,format='csr')
    H=Hhist+kron(eye(m+1),csr_matrix(phys),format='csr')
    # Purification columns of an acquired orthogonal record, not its secret cause.
    _,vv=np.linalg.eigh(osc);initial=np.zeros((d,2),complex)
    initial[:9,0]=vv[:,0]/math.sqrt(2);initial[9:,1]=vv[:,0]/math.sqrt(2)
    psi=np.kron(np.eye(m+1)[:,0,None],initial)
    actual=expm_multiply(-1j*T*H,psi)
    wave=expm(-1j*T*(clock+Lambda*np.eye(m+1)))[:,0]
    data=expm(-1j*phys*(T-t0))@G@initial
    ref=np.kron(wave[:,None],data)
    overlap=np.vdot(actual,ref);dist=math.sqrt(max(0,1-abs(overlap)**2))
    P0=binom.cdf(1,m,math.sin(jc*t0)**2);Ar=jc*math.sqrt(m)
    bound=ecut*t0+2*math.sqrt(P0)+4*Ar*(T-t0)*math.sqrt(P0)
    ei=np.vdot(psi,H@psi).real;ef=np.vdot(actual,H@actual).real
    active=float(np.vdot(actual,kron(eye(m+1),csr_matrix(phys))@actual).real)
    target=float(np.vdot(ref,kron(eye(m+1),csr_matrix(phys))@ref).real)
    assert dist<bound and abs(ei-ef)<2e-8
    assert abs(active-target)<=ecut*dist+1e-10
    return dict(physical_dimension=d,clock_states=m+1,clock_mean=Lambda,physical_cutoff=float(ecut),
        source_runtime_after_prefix=T-t0,prefix_time=t0,physical_total_runtime=T,
        joint_purification_distance=dist,joint_bound=bound,tail_probability=P0,
        physical_energy_actual=active,physical_energy_target=target,
        weighted_energy_error=abs(active-target),weighted_bound=float(ecut*dist),
        total_energy_initial=float(ei),energy_conservation_residual=float(ef-ei),
        boundary='finite three-level oscillators and same always-on Hamiltonian; no continuum spatial outlet or moving-action match')

if __name__=='__main__':
    assert not (HERE/'FREEZE.sha256').exists()
    result=calc();(HERE/'INSTALLATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
