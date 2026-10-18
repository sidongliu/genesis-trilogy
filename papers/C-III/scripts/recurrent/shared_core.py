"""One Hamiltonian: pointer read, physical repair, record-selected two-port exchange.

Finite zero-gap pointer/logic architecture, NOT covariant material/CFT hardware.
The 128 purification columns retain every initial mixed-state reference.
"""
from pathlib import Path
import itertools, json, math
import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix,kron,eye,bmat
from scipy.sparse.linalg import expm_multiply
HERE=Path(__file__).resolve().parent
bits=lambda z: [(z>>(7-j))&1 for j in range(8)]
number=lambda xs:sum(v<<(7-j) for j,v in enumerate(xs))
# Bit order: w,g,m,routine,sensor-pilot,frame-pilot,cold,hot.
def cn(c,t):
    row=[]
    for z in range(256):
        xs=bits(z);xs[t]^=xs[c];row.append(number(xs))
    return csr_matrix((np.ones(256),(row,np.arange(256))),shape=(256,256))

h=.05;eps=.1;Th=.7;To=1.4;theta=.7;J=.06;m=8
T=np.array([[h**(x^y).bit_count()*(1-h)**(3-(x^y).bit_count()) for y in range(8)] for x in range(8)])
prior=np.array([h**x.bit_count()*(1-h)**(3-x.bit_count()) for x in range(8)])
L=np.array([[(x.bit_count()%2==p)*(1-eps if ((x>>1)&1)==g else eps)*
    (1-eps if ((x>>2)&1)==f else eps) for x in range(8)]
    for p,g,f in itertools.product(range(2),repeat=3)])
choices=[0,1,2,4];mapping=[]
for o in range(8):
    q=prior*L[o];q/=q.sum();scores=[]
    for a in choices:
        pred=q[np.arange(8)^a]@T
        scores.append(q[a]+sum(max(pred[b]*L[o2,b] for b in choices) for o2 in range(8)))
    mapping.append(choices[int(np.argmax(scores))])
K=np.zeros((4,4));K[1,2]=K[2,1]=1;S=expm(-1j*theta*K)
row=[];col=[];value=[]
for z in range(256):
    xs=bits(z);o=4*xs[3]+2*xs[4]+xs[5];a=mapping[o]
    target=xs.copy()
    if a:target[{1:0,2:1,4:2}[a]]^=1
    block=S if a else np.eye(4)
    for out in range(4):
        if abs(block[out,2*xs[6]+xs[7]])>1e-15:
            target[6]=out//2;target[7]=out%2
            row.append(number(target));col.append(z);value.append(block[out,2*xs[6]+xs[7]])
V=csr_matrix((value,(row,col)),shape=(256,256))
gates=[cn(0,3),cn(1,3),cn(2,3),cn(1,4),cn(2,5),V,eye(256),eye(256)]
energies=np.array([bits(z)[6]+bits(z)[7] for z in range(256)])
H0=csr_matrix(np.diag(energies));blocks=[[None]*(m+1) for _ in range(m+1)]
for j in range(m+1):blocks[j][j]=H0+eye(256)*J*m
for j,G in enumerate(gates,1):
    blocks[j][j-1]=J*math.sqrt(j*(m-j+1))*G
    blocks[j-1][j]=blocks[j][j-1].conj().T
H=bmat(blocks,format='csr');bare=kron(eye(m+1),H0,format='csr')
assert np.max(np.abs((H@bare-bare@H).data),initial=0)<1e-14
nc=1/(1+math.exp(1/Th));no=1/(1+math.exp(1/To))
probs=[];basis=[]
for x in range(256):
    xs=bits(x)
    if xs[3]:continue
    pr=np.prod([h if xs[j] else 1-h for j in range(3)])
    pr*=np.prod([eps if xs[j] else 1-eps for j in [4,5]])
    pr*= (nc if xs[6] else 1-nc)*(no if xs[7] else 1-no)
    basis.append(x);probs.append(pr)
assert len(basis)==128 and abs(sum(probs)-1)<1e-13
Psi=np.zeros(((m+1)*256,128),complex)
Psi[basis,np.arange(128)]=np.sqrt(probs)
expected=Psi[:256].copy()
for gate in gates:expected=gate@expected
time=math.pi/(2*J)
expected=np.exp(-1j*energies*time)[:,None]*expected*np.exp(-1j*J*m*time)*(-1j)**m
actual=expm_multiply(-1j*H*time,Psi,traceA=-1j*H.diagonal().sum()*time)
target=np.zeros_like(Psi);target[-256:]=expected
distance=float(np.linalg.norm(actual-target)) # purification bound, all refs kept.
assert distance<1e-10
rho=expected@expected.conj().T;diag=np.diag(rho).real
success=float(sum(diag[x] for x in range(256) if bits(x)[:3]==[0,0,0]))
repair=float(sum(probs[k] for k,x in enumerate(basis) if mapping[
    4*(sum(bits(x)[:3])%2)+2*(bits(x)[1]^bits(x)[4])+(bits(x)[2]^bits(x)[5])]))
initial_energy=float(sum(p*energies[x] for p,x in zip(probs,basis)))
final_energy=float(np.dot(diag,energies))
cold_final=float(sum(diag[x]*bits(x)[6] for x in range(256)))
Q=cold_final-nc;formula=repair*math.sin(theta)**2*(no-nc)
assert abs(success-.97109)<1e-12 and abs(Q-formula)<1e-12
def entropy(r):
    ev=np.linalg.eigvalsh((r+r.conj().T)/2)
    assert ev.min()>-1e-12
    ev=ev[ev>1e-14]
    return float(-np.dot(ev,np.log(ev)))
def reduced(r,keep):
    tensor=r.reshape([2]*16);live=list(range(8))
    for j in reversed(range(8)):
        if j not in keep:
            k=live.index(j);tensor=np.trace(tensor,axis1=k,axis2=k+len(live));live.remove(j)
    return tensor.reshape(2**len(keep),2**len(keep))
rho_initial=Psi[:256]@Psi[:256].conj().T
SM0=entropy(reduced(rho_initial,list(range(6))))
SM1=entropy(reduced(rho,list(range(6))))
cold=reduced(rho,[6]);hot=reduced(rho,[7])
delta_sc=entropy(cold)-entropy(np.diag([1-nc,nc]))
delta_so=entropy(hot)-entropy(np.diag([1-no,no]))
Dc=Q/Th-delta_sc;Do=-Q/To-delta_so
information=SM1+entropy(cold)+entropy(hot)-entropy(rho)
ledger=(1/Th-1/To)*Q-(Dc+Do+information-(SM1-SM0))
assert abs(ledger)<2e-13
out=dict(physical_registers=8,clock_states=9,total_dimension=2304,purification_columns=128,
    endpoint_purification_error=distance,clock_mean_energy=J*m,clock_interaction_cutoff=2*J*m,
    apparatus_energy_cutoff=2+2*J*m,initial_mean_energy=initial_energy+J*m,
    bare_energy_residual=final_energy-initial_energy,body_restoration_failure=1-success,
    repair_probability=repair,actual_cold_energy_gain=Q,source_formula=formula,
    noise='body h=.05; two paid noisy pilot preparations epsilon=.1; routine blank pure',
    program=mapping,controller_entropy_change=SM1-SM0,
    reservoir_relative_entropies=[Dc,Do],joint_output_total_correlation=information,
    full_controller_ledger_residual=ledger,
    ledger_scope='Physical mixed reservoirs initially independent of six-bit controller; bath purification columns are retained in vector certificate but are NOT folded into the initially independent ledger controller.',
    scope='exact first two-step decision with actual CNOT records, held body, repair and contact in one positive conserved H; finite supplied hardware, not cyclic or moving relativistic apparatus')
(HERE/'SHARED_CORE.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
