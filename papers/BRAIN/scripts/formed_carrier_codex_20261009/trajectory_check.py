"""Random Gaussian unitary trajectories: separate check of noisy pulse dynamics."""
from pathlib import Path
import json
import math
import numpy as np
from checks import GAMMA, AMPLITUDE, HORIZON, AVALS, D, frame, gate_perm

HERE = Path(__file__).resolve().parent

def run(seed,steps,runs=40000):
    rng = np.random.default_rng(seed)
    n = 64
    # Explicit body/reference pure states, not logical-coherence compression.
    psi = np.zeros((runs,D,2),complex)
    psi[:,8,1] = 1/math.sqrt(2) # site 0 excited, reference |1>
    psi[:,4,0] = 1/math.sqrt(2) # site 1 excited, reference |0>
    def noise(time):
        nonlocal psi
        w = rng.normal(size=(runs,2))*math.sqrt(GAMMA*time)
        phases = np.exp(-1j*(w@AVALS.T))
        psi *= phases[:,:,None]
    noise(n)
    word = [('swap',1,2),('swap',2,3),('flip',3)]
    dt = 1/steps
    z = (np.exp(-1j*AMPLITUDE*dt/2)-1)/2
    for gate in word:
        perm = gate_perm(gate)
        for _ in range(steps):
            # Strang split: exact positive-projector half gate, stochastic phase, half gate.
            psi += z*(psi-psi[:,perm,:])
            noise(dt)
            psi += z*(psi-psi[:,perm,:])
    noise(HORIZON-n-len(word))
    e = frame(0,3,-1)
    overlap = (psi[:,:,0]@e[:,0].conj()+psi[:,:,1]@e[:,1].conj())/math.sqrt(2)
    losses = 1-np.abs(overlap)**2
    target = next(r for r in json.loads((HERE/'RESULTS.json').read_text())['frames']
                  if r['pair'] == [0,3] and r['sign'] == -1)
    exact = 1-target['u']-target['v']*math.exp(-4*GAMMA*n)
    norm = np.sum(np.abs(psi)**2,axis=(1,2))
    mean = float(losses.mean()); se=float(losses.std(ddof=1)/math.sqrt(runs))
    assert np.max(np.abs(norm-1)) < 5e-12
    assert abs(mean-exact) < 6*se+1e-6
    return dict(seed=seed,steps_per_gate=steps,runs=runs,
        risk=mean,se=se,exact_lindblad=exact,z=(mean-exact)/se,
        max_norm_error=float(np.max(np.abs(norm-1))),
        discretization='Finite Strang split check, not an interval-certified exact stochastic solver.')

if __name__ == '__main__':
    result = dict(method='Explicit 16-dimensional four-site computational-basis amplitudes with 2-dimensional retained reference; independent Gaussian increments.',
        rows=[run(77403,40),run(77404,80)],scope='Root informed self-check, separate representation, not cross-model review.')
    (HERE/'TRAJECTORY.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
