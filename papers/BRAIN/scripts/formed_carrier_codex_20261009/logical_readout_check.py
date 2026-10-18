"""Noncommuting payload effects from the retained code frame and one read port."""
from pathlib import Path
import json
import math
import numpy as np
from scipy.linalg import expm
from checks import D, PAIRS, BITS, ESEED, route, frame, gate_perm, hamiltonian, NU

HERE = Path(__file__).resolve().parent
z = np.diag([1.,-1.])
y = np.array([[0,-1j],[1j,0]])
physical_z = np.diag(1-2*BITS[:,0])
rotation = expm(-.5j*hamiltonian(('swap',0,1)).toarray())
rows = []
for i,j in PAIRS:
    for sign in [1,-1]:
        word = route(i,j)+([('flip',j)] if sign == -1 else [])
        w = np.eye(D,dtype=complex)
        for gate in word:
            w = w[gate_perm(gate)]
        e = frame(i,j,sign)
        decoded = w.conj().T@e
        assert np.max(np.abs(decoded-ESEED)) < 1e-15
        zread = decoded.conj().T@physical_z@decoded
        yread = decoded.conj().T@rotation.conj().T@physical_z@rotation@decoded
        err = max(np.max(np.abs(zread-z)),np.max(np.abs(yread+y)))
        commutator = np.linalg.norm(zread@yread-yread@zread,ord=2)
        effect_z = (np.eye(2)+NU*zread)/2
        effect_y = (np.eye(2)+NU*yread)/2
        effect_commutator = np.linalg.norm(effect_z@effect_y-effect_y@effect_z,ord=2)
        assert err < 1e-14 and abs(commutator-2) < 1e-14
        assert abs(effect_commutator-NU**2/2) < 1e-14
        rows.append(dict(pair=[i,j],sign=sign,operator_residual=float(err),
            observable_commutator=float(commutator),effect_commutator=float(effect_commutator),
            decoding_gates=len(word),extra_rotation_time=.5))
out = dict(rows=rows,scope='Ideal physical pulse/readout operators; access noise and tolerances are analytically bounded, not free readout or simultaneous measurement.')
(HERE/'LOGICAL_READOUT.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(frames=len(rows),max_residual=max(r['operator_residual'] for r in rows)),indent=2))
