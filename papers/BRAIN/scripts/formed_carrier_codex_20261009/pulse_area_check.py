"""Finite pulse-area tolerance with noise active and a retained reference."""
from pathlib import Path
import json
import math
import numpy as np
from scipy.sparse.linalg import expm_multiply
from checks import D, PAIRS, INPUTS, GAMMA, route, frame, generator

HERE = Path(__file__).resolve().parent
EPS = 2**-16

if __name__ == '__main__':
    rng = np.random.default_rng(80403)
    results = []
    for i,j in PAIRS:
        for sign in [1,-1]:
            word = route(i,j)+([('flip',j)] if sign == -1 else [])
            errors = rng.uniform(-EPS,EPS,size=len(word))
            states = INPUTS.copy()
            time = 0.
            for gate,delta in zip(word,errors):
                duration = 1+delta/math.pi
                time += duration
                states = expm_multiply(generator(gate)*duration,states)
            matrices = [states[:,a].reshape(D,D,order='F') for a in range(3)]
            choi = np.block([[matrices[0],matrices[2]],
                            [matrices[2].conj().T,matrices[1]]])/2
            e = frame(i,j,sign)
            target = np.r_[e[:,0],e[:,1]]/math.sqrt(2)
            ideal = np.outer(target,target.conj())
            error = np.sum(np.abs(np.linalg.eigvalsh(choi-ideal)))/2
            certificate = 16*GAMMA*time+np.abs(errors).sum()/2
            assert error <= certificate+1e-12
            results.append(dict(pair=[i,j],sign=sign,angles=errors.tolist(),
                actual_duration=time,choi_halftrace=float(error),certificate=float(certificate)))
    out = dict(maximum_area_error=EPS,max_five_pulse_contribution=5*EPS/2,
        rows=results,scope='Root self-check; reference Choi halftrace, not a numerical diamond-norm equality claim.')
    (HERE/'PULSE_AREA.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(max_pulse_contribution=out['max_five_pulse_contribution'],
        largest_choi_halftrace=max(r['choi_halftrace'] for r in results)),indent=2))
