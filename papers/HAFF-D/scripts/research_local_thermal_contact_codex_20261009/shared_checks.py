"""One finite meter clock in the mean material action, not a microscopic reservoir.
Source covariance is the specified local-contact output in eta. Both ports and
the microscopic reservoir completion are NOT represented as quantum degrees here.
"""
from pathlib import Path
import json,math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix,eye as seye,kron as skron,csr_matrix
HERE=Path(__file__).resolve().parent
I=np.eye(2);X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1])
plus=np.array([1,1])/math.sqrt(2);zero=np.array([1,0]);pp=(I+Y)/2
CY=np.kron(I-pp,np.eye(4))+np.kron(pp,np.kron(X,I))
SW=np.zeros((8,8),complex)
for p in range(2):
 for r in range(2):
  for b in range(2):SW[b*4+r*2+p,p*4+r*2+b]=1
lam=.02;eps=.02;T=80.;m=128;J=math.pi/(2*T);Lambda=J*m;dim=8*(m+1)
clock=lil_matrix((dim,dim),dtype=complex)
for j in range(1,m+1):
    U=CY if j==m-1 else SW if j==m else np.eye(8)
    edge=J*math.sqrt(j*(m-j+1));clock[j*8:(j+1)*8,(j-1)*8:j*8]=edge*U
    clock[(j-1)*8:j*8,j*8:(j+1)*8]=edge*U.conj().T
HH=clock.tocsr()+(Lambda+2*eps)*seye(dim,format='csr')
ZZ=skron(seye(m+1),csr_matrix(np.kron(Z,np.eye(4))),format='csr')
Rone=skron(seye(m+1),csr_matrix(np.kron(I,np.kron(np.diag([0,1]),I))),format='csr')
psi0=np.kron(np.eye(m+1)[0],np.kron(np.kron(plus,zero),plus))
# Antiunitary C = (-1)^clock X_P X_B K.  Its centered Hamiltonian
# changes sign, so C-invariant initial data keep <Z_P>=0 exactly.
# This uses these specified gates and blank, not all possible meters.
CQ=skron(csr_matrix(np.diag((-1.)**np.arange(m+1))),
         csr_matrix(np.kron(X,np.kron(I,X))),format='csr')
center=HH-(Lambda+2*eps)*seye(dim,format='csr')
def sparse_max(matrix):
    return float(np.max(abs(matrix.data))) if matrix.nnz else 0.
symmetry=dict(clock_residual=sparse_max(CQ@center.conjugate()@CQ+center),
    force_residual=sparse_max(CQ@ZZ.conjugate()@CQ+ZZ),
    initial_residual=float(np.linalg.norm(CQ@psi0.conjugate()-psi0)))
assert max(symmetry.values())<1e-13
k=.01;phi0=3.;M0=10.;stiff=100.;bplus=1.95;bminus=2.05
Cp=phi0*phi0-bplus*bplus;R0=math.sqrt(phi0*phi0-bminus*bminus)
Aprime0=-phi0*M0/(bplus*bminus);phistar=phi0-Aprime0/stiff
offset=M0-Aprime0*Aprime0/(2*stiff);reserve0=2.34
internal0=Lambda+2*eps;rest=offset-reserve0-internal0
assert rest>0
a=k/(24*math.pi)
def run(q,method='DOP853',tol=2e-9):
    def src_rhs(eta,y):
        R,d=y;return [R*d,(k*q-R*d)/a-d*d/2]
    src=solve_ivp(src_rhs,[0,130],[R0,k*q/R0],method='Radau',rtol=2e-11,atol=1e-13,dense_output=True)
    assert src.success
    # phi, velocity, source reserve, eta, integral internal dilaton work;
    # all P,R,B,clock amplitudes kept throughout the same physical trajectory.
    initial=np.concatenate((np.array([phi0,0,reserve0,0,0],complex),psi0))
    def rhs(t,y):
        phi,w,reserve,eta,work=y[:5].real;psi=y[5:]
        Zpsi=ZZ@psi;Hpsi=HH@psi+lam*(phi-phi0)*Zpsi
        norm=float(np.vdot(psi,psi).real)
        internal=float(np.vdot(psi,Hpsi).real)/norm;zexpect=float(np.vdot(psi,Zpsi).real)/norm
        mass=rest+.5*stiff*(phi-phistar)**2+reserve+internal
        A=stiff*(phi-phistar)+lam*zexpect
        R,delta=src.sol(eta)
        bp=math.sqrt(w*w+phi*phi-Cp);bn=bp+k*mass;z=(bn-w)/R
        power=R*delta/(k*z*z)
        acc=(bp*power-A*bp*bn)/mass-phi
        c=np.array([w,acc,-power,1/z,lam*w*zexpect],complex)
        return np.concatenate((c,-1j*Hpsi))
    sol=solve_ivp(rhs,[0,T],initial,method=method,rtol=tol,atol=tol/100,max_step=.08,dense_output=True)
    assert sol.success
    grid=np.linspace(0,T,1001);yy=sol.sol(grid);phi,w,reserve,eta,work=yy[:5].real
    norms=[];junction=[];energy_balance=[];forces=[];internals=[]
    for i in range(len(grid)):
        psi=yy[5:,i];norms.append(float(np.vdot(psi,psi).real))
        z=float(np.vdot(psi,ZZ@psi).real)/norms[-1];forces.append(lam*z)
        internal=float(np.vdot(psi,HH@psi+lam*(phi[i]-phi0)*(ZZ@psi)).real)/norms[-1];internals.append(internal)
        mass=rest+.5*stiff*(phi[i]-phistar)**2+reserve[i]+internal
        bp=math.sqrt(w[i]*w[i]+phi[i]*phi[i]-Cp);bn=bp+k*mass
        R=src.sol(eta[i])[0]
        junction.append(phi[i]*phi[i]-bn*bn+w[i]*w[i]-R*R)
        energy_balance.append(internal-internal0-work[i])
    final=yy[5:,-1].copy();final/=np.linalg.norm(final)
    p=float(np.vdot(final,Rone@final).real)
    # Reduced probe product distance with all retained internal references.
    tensor=final.reshape(m+1,2,2,2).transpose(1,0,2,3).reshape(2,-1)
    probe=tensor@tensor.conj().T
    reset_distance=float(np.linalg.eigvalsh(probe-np.outer(plus,plus)).__abs__().sum()/2)
    # Pure-state full-reference replacement distance, target the normalized X+ component.
    target_rest=plus.conj()@tensor;prob_xplus=float(np.vdot(target_rest,target_rest).real)
    joint_reset_distance=math.sqrt(max(0,1-prob_xplus))
    mass_final=rest+.5*stiff*(phi[-1]-phistar)**2+reserve[-1]+internals[-1]
    assert max(abs(np.array(norms)-1))<1e-7
    assert max(abs(np.array(junction)))<1e-7
    assert max(abs(np.array(energy_balance)))<1e-7
    assert min(reserve)>0 and np.min(phi-src.sol(eta)[0])>0
    return dict(q=q,method=method,clock_states=m+1,clock_mean=Lambda,internal_initial=internal0,rest_mass=rest,
        Phi_final=float(phi[-1]),Phi_range=[float(min(phi)),float(max(phi))],source_reserve_final=float(reserve[-1]),
        mass_final=float(mass_final),eta_final=float(eta[-1]),record_one=p,
        reduced_probe_reset_distance=reset_distance,full_internal_reference_reset_distance=joint_reset_distance,
        clock_final_probability=float(np.vdot(final[-8:],final[-8:]).real),
        norm_residual=float(max(abs(np.array(norms)-1))),junction_residual=float(max(abs(np.array(junction)))),
        internal_work_residual=float(max(abs(np.array(energy_balance)))),
        additional_force_range=[min(forces),max(forces)],
        scope='Same finite quantum meter clock and mean support; source contact state supplied in eta, microscopic reservoir/both-port stress not solved.')
rows=[run(q) for q in [.01,.02]]
secondary=run(.02,method='RK45',tol=1e-10)
comparison=max(abs(rows[-1][key]-secondary[key]) for key in ['Phi_final','source_reserve_final','mass_final','eta_final','record_one'])
assert comparison<2e-7
result=dict(runs=rows,secondary=secondary,secondary_max_difference=comparison,symmetry=symmetry,
    actual_record_TV=abs(rows[1]['record_one']-rows[0]['record_one']),
    scope='Root informed mean-field realization; not a complete local microscopic apparatus or independent audit.')
(HERE/'SHARED.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
