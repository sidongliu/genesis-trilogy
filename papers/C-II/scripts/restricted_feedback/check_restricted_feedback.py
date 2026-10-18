"""Finite instrument check of the new restricted-feedback proposition only."""
import json
import numpy as np
from itertools import product

I=np.eye(2,dtype=complex)
X=np.array([[0,1],[1,0]],complex)
Z=np.diag([1,-1]).astype(complex)
rho=np.array([[.4,.2+.1j],[.2-.1j,.6]],complex)
dephased=np.diag(np.diag(rho))
energy=I+Z
errors=[]
rows=[]
for history in product((0,1),repeat=4):
    states=[rho.copy(),dephased.copy()]
    prefix=()
    for y in history:
        p=.2 if sum(prefix)%2 else .7
        diag=np.diag(np.sqrt([p,1-p]) if y==0 else np.sqrt([1-p,p]))
        gate=X if (sum(prefix)+y)%2 else I
        k=gate@diag
        states=[k@s@k.conj().T for s in states]
        prefix+= (y,)
    pair=[(np.trace(s).real,np.trace(s@energy).real) for s in states]
    err=float(np.max(np.abs(np.array(pair[0])-pair[1])))
    errors.append(err)
    rows.append({'history':list(history),'probability':float(pair[0][0]),'unnormalized_energy':float(pair[0][1])})
assert max(errors)<1e-14
assert abs(sum(r['probability'] for r in rows)-1)<1e-14
# Rotation is deliberately outside the diagonal-preserving permission class.
Y=np.array([[0,-1j],[1j,0]])
U=(I-1j*Y)/np.sqrt(2)
plus=(I+X)/2
minus=(I-X)/2
values=[float(np.trace(U@s@U.conj().T@energy).real) for s in (plus,minus)]
assert abs(abs(values[0]-values[1])-2)<1e-14
print(json.dumps({'status':'pass','maximum_closed_protocol_residual':max(errors),
 'outside_permission_energies':values,'histories':rows,
 'scope':'Finite adaptive instrument check, not scalar-field simulation or proof of MC. Common-source corollary checked by analytic composition of existing C-II propositions.'},indent=2))
