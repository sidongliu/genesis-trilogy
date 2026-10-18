"""Actual Y record, true SWAP and terminal-clock certificate, all references retained."""
from pathlib import Path
import numpy as np,json,math
from scipy.linalg import expm
from scipy.sparse import lil_matrix,csr_matrix,kron as skron,eye as seye
from scipy.sparse.linalg import expm_multiply
from scipy.special import gammaln,logsumexp
HERE=Path(__file__).resolve().parent
I=np.eye(2);X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1])
plus=np.array([1,1])/math.sqrt(2);zero=np.array([1,0]);Pplus=(I+Y)/2
# Data order P,record R,blank B; auxiliary reference A appended.
CY=np.kron(I-Pplus,np.eye(4))+np.kron(Pplus,np.kron(X,I))
swap=np.zeros((8,8),complex)
for p in range(2):
 for r in range(2):
  for b in range(2):swap[b*4+r*2+p,p*4+r*2+b]=1
G=swap@CY;ZP=np.kron(Z,np.eye(4))
rows=[];rng=np.random.default_rng(90483)
for phase in [.01,.2,.6]:
    probe=expm(-1j*phase*Z)@plus
    inp=np.kron(np.kron(probe,zero),plus);out=G@inp
    prob=sum(abs(out[p*4+1*2+b])**2 for p in range(2) for b in range(2))
    target=(1+math.sin(2*phase))/2
    assert abs(prob-target)<1e-13
    reshape=out.reshape(2,4);red=reshape@reshape.conj().T
    assert np.linalg.norm(red-np.outer(plus,plus))<1e-13
    rows.append(dict(phase=phase,record_plus=prob,target=target))
# Entangled P-A: use explicit tensor permutation, not just probe marginal.
ent=rng.normal(size=4)+1j*rng.normal(size=4);ent/=np.linalg.norm(ent);ent=ent.reshape(2,2)
inp=np.einsum('pa,r,b->prba',ent,zero,plus).reshape(-1)
out=np.kron(G,I)@inp
red=out.reshape(2,8);red=red@red.conj().T
product_res=float(np.linalg.norm(red-np.outer(plus,plus)))
assert product_res<1e-13
# Positive one-shot generator checks, with an explicit bounded detuning.
g=1.;Hm=np.kron(Pplus,np.kron(g*(I-X),I));Hs=g*(np.eye(8)-swap)
dt=math.pi/(2*g);det=.00032
actual=expm(-1j*(Hs+det*ZP)*dt)@expm(-1j*(Hm+det*ZP)*dt)
operator_error=float(np.linalg.norm(actual-G,2));certificate=2*dt*det
assert operator_error<=certificate+1e-12
assert np.linalg.eigvalsh(Hm).min()>-1e-12 and np.linalg.eigvalsh(Hs).min()>-1e-12
def late_certificate(m,r,T,t0,lamD):
    J=math.pi/(2*T);p=math.sin(J*t0)**2
    js=np.arange(m-r,m+1);logs=gammaln(m+1)-gammaln(js+1)-gammaln(m-js+1)+js*math.log(p)+(m-js)*math.log1p(-p)
    logP=float(logsumexp(logs));sq=math.exp(logP/2)
    A=J*sum(math.sqrt(j*(m-j+1)) for j in range(m-r+1,m+1))
    bound=2*A*t0*sq+2*sq+lamD*(T-t0)
    return dict(m=m,r=r,T=T,t0=t0,J=J,log_tail=logP,A=A,
        bound=bound,clock_mean=J*m,clock_states=m+1)
large=late_certificate(100000,2,80,78,.00032)
assert large['bound']<.0007
# Direct sparse clock+probe integration for a smaller regulator.
m=16;r=2;T=20.;t0=5.;J=math.pi/(2*T);det=.0003
H=lil_matrix(((m+1)*8,(m+1)*8),dtype=complex)
F=lil_matrix((m+1,m+1),dtype=complex)
for j in range(1,m+1):
    gate=CY if j==m-1 else swap if j==m else np.eye(8)
    a=J*math.sqrt(j*(m-j+1));H[j*8:(j+1)*8,(j-1)*8:j*8]=a*gate
    H[(j-1)*8:j*8,j*8:(j+1)*8]=a*gate.conj().T
    F[j,j-1]=F[j-1,j]=a
H=H.tocsr()+J*m*seye((m+1)*8,format='csr')+det*skron(seye(m+1),csr_matrix(ZP))
inp_data=np.kron(np.kron(plus,zero),plus);initial=np.kron(np.eye(m+1)[0],inp_data)
v=expm_multiply(-1j*T*H,initial)
target=np.kron(np.eye(m+1)[m],G@expm(-1j*det*t0*ZP)@inp_data)
actual_dist=math.sqrt(max(0,1-abs(np.vdot(target,v))**2))
small=late_certificate(m,r,T,t0,det);assert actual_dist<small['bound']
result=dict(record=rows,all_reference_product_residual=product_res,
    positive_gate_generator_error=operator_error,gate_detuning_bound=certificate,
    terminal_clock_large=large,terminal_clock_small=dict(**small,actual_joint_distance=actual_dist),
    scope='Finite paid coherent blank and record; clock/body trajectory not reset or claimed free.')
(HERE/'METER.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
