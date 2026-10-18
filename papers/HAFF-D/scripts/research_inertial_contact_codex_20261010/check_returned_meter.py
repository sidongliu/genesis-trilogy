"""Physical finite Y meter on the common-action scalar support.

Informed reuse of the specified LC gates, with new mechanical source histories.
Symmetry proves mean-force cancellation; vector evolution checks actual records.
"""
from pathlib import Path
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix,eye,kron,csr_matrix
import check_moving as moving

HERE=Path(__file__).resolve().parent
Id=np.eye(2);X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1])
plus=np.ones(2)/math.sqrt(2);zero=np.array([1,0]);Py=(Id+Y)/2
CY=np.kron(Id-Py,np.eye(4))+np.kron(Py,np.kron(X,Id))
SW=np.zeros((8,8),complex)
for p in range(2):
 for r in range(2):
  for b in range(2):SW[b*4+r*2+p,p*4+r*2+b]=1
m=128;T=80.;jc=math.pi/(2*T);Lambda=jc*m;eps=.02;lam=.02
dim=8*(m+1);base=lil_matrix((dim,dim),dtype=complex)
for j in range(1,m+1):
 gate=CY if j==m-1 else SW if j==m else np.eye(8)
 edge=jc*math.sqrt(j*(m-j+1))
 base[j*8:(j+1)*8,(j-1)*8:j*8]=edge*gate
 base[(j-1)*8:j*8,j*8:(j+1)*8]=edge*gate.conj().T
base=base.tocsr();HH=base+(Lambda+2*eps)*eye(dim,format='csr')
ZZ=kron(eye(m+1),csr_matrix(np.kron(Z,np.eye(4))),format='csr')
CQ=kron(csr_matrix(np.diag((-1.)**np.arange(m+1))),csr_matrix(np.kron(X,np.kron(Id,X))),format='csr')
psi0=np.kron(np.eye(m+1)[0],np.kron(np.kron(plus,zero),plus)).astype(complex)
def mx(a):return float(np.max(abs(a.data))) if a.nnz else 0.
sym=dict(clock=mx(CQ@base.conjugate()@CQ+base),
         force=mx(CQ@ZZ.conjugate()@CQ+ZZ),initial=float(np.linalg.norm(CQ@psi0.conjugate()-psi0)))
assert max(sym.values())<1e-13

def run(A,tol=2e-10,method='DOP853'):
    # Symmetry makes the geometry identical to the previously derived scalar ODE.
    # Include the complete clock mean from time zero by reducing positive rest mass.
    init=[0.,A,0.,math.sqrt(2*(moving.E0-.55*A*A)/moving.J),3.,0.,moving.cp0,moving.cm0,0.,0.,0.,0.,0.]
    def crhs(t,z):
        th,y,v,vy,phi,w,cp,cm,uu,vv,eta,phase,export=z
        e=moving.energy(th,y,v,vy);M=moving.rest+moving.U(phi)+moving.eps+e
        bp=math.sqrt(w*w+phi*phi-cp);bm=math.sqrt(w*w+phi*phi-cm);P=moving.gamma*v*v/2
        return [v,vy,(-(th-y)-moving.gamma*v)/10,(-(y-th)-.1*y)/20,w,
            (bp*P-bm*P-moving.Up(phi)*bp*bm)/M-phi,-2*.01*P*(bp+w),2*.01*P*(bm-w),
            1/(bp+w),1/(bm-w),math.sqrt(cm)/(bm-w),phi-3,2*P]
    geom=solve_ivp(crhs,[0,T],init,rtol=3e-11,atol=2e-12,max_step=.03,dense_output=True)
    def rhs(t,psi):return -1j*(HH@psi+lam*(geom.sol(t)[4]-3)*(ZZ@psi))
    sol=solve_ivp(rhs,[0,T],psi0,method=method,rtol=tol,atol=tol/100,max_step=.08,dense_output=True)
    assert sol.success
    grid=np.linspace(0,T,801);norm=force=mean=0.
    for t in grid:
        psi=sol.sol(t);nn=np.vdot(psi,psi).real;dh=lam*(geom.sol(t)[4]-3)
        norm=max(norm,abs(nn-1));force=max(force,abs(lam*np.vdot(psi,ZZ@psi).real/nn))
        mean=max(mean,abs(np.vdot(psi,HH@psi+dh*(ZZ@psi)).real/nn-(Lambda+2*eps)))
    psi=sol.y[:,-1];psi/=np.linalg.norm(psi);ten=psi.reshape(m+1,2,2,2)
    p=float(np.sum(abs(ten[:,:,1,:])**2))
    # Complete retained internal reference, not just the probe marginal.
    mat=ten.transpose(1,0,2,3).reshape(2,-1);pplus=float(np.linalg.norm(plus@mat)**2)
    joint_reset=math.sqrt(max(0,1-pplus))
    pp=mat@mat.conj().T
    reduced=float(np.sum(abs(np.linalg.eigvalsh(pp-np.outer(plus,plus))))/2)
    clockprob=float(np.sum(abs(ten[-1])**2))
    return dict(A=A,record_one=p,force_residual=float(force),mean_energy_residual=float(mean),norm_residual=float(norm),
        clock_terminal_probability=clockprob,full_reference_reset_distance=joint_reset,reduced_reset_distance=reduced,
        mechanical_geometry_end=geom.y[:,-1].tolist(),method=method)

if __name__=='__main__':
    assert not (HERE/'FREEZE.sha256').exists()
    rows=[run(A) for A in [.5,1.3]];second=run(1.3,tol=1e-11,method='RK45')
    diff=abs(rows[-1]['record_one']-second['record_one'])
    assert max(r['force_residual'] for r in rows)<1e-12
    assert max(r['norm_residual'] for r in rows)<1e-8 and diff<1e-8
    assert all(.49<r['record_one']<.52 and r['clock_terminal_probability']>.999 for r in rows)
    rest=moving.rest+moving.eps-(Lambda+2*eps);assert rest>0
    result=dict(symmetry=sym,clock_states=m+1,clock_mean=Lambda,clock_spectral_cutoff=2*Lambda,
        internal_initial_mean=Lambda+2*eps,common_rest_mass=rest,runs=rows,secondary_record_difference=diff,
        actual_record_TV=abs(rows[0]['record_one']-rows[1]['record_one']),
        statement='shared conserved mean support, classical scalar source, actual finite quantum terminal record and SWAP; not the complete thermal cycle')
    (HERE/'RETURNED_METER.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
