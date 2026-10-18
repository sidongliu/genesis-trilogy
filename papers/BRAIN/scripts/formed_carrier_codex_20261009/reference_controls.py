"""Independent apparatus history and falsely paired diagnostic records."""
from pathlib import Path
import json
import math
import numpy as np
from checks import PAIRS, SIGNS, GROUP, decode_graph, GAMMA, HORIZON, ETA

HERE = Path(__file__).resolve().parent

def controls(seed,runs=20000,n=64):
    rng = np.random.default_rng(seed)
    data = json.loads((HERE/'RESULTS.json').read_text())
    frames = data['frames']
    donor_groups = np.tile(np.array([0,0,1,1]),(runs,1))
    # Three equiprobable labelled balanced partitions via random site permutations.
    perm = np.argsort(rng.random((runs,4)),axis=1)
    donor_groups = np.take_along_axis(donor_groups,perm,axis=1)
    donor_signs = rng.choice([-1,1],size=(runs,4))
    own = np.zeros((runs,len(PAIRS)),np.int32)
    donor = np.zeros_like(own)
    shuffled = np.zeros_like(own)
    for _ in range(n):
        x = rng.choice([-1,1],size=(runs,2))
        y = x[:,GROUP]*SIGNS*np.where(rng.random((runs,4))<ETA,-1,1)
        own += np.column_stack([y[:,i]*y[:,j] for i,j in PAIRS])
        xd = rng.choice([-1,1],size=(runs,2))
        yd = np.take_along_axis(xd,donor_groups,axis=1)*donor_signs*\
             np.where(rng.random((runs,4))<ETA,-1,1)
        donor += np.column_stack([yd[:,i]*yd[:,j] for i,j in PAIRS])
        # Fresh independent fair signs implement the erased pairing population law.
        ys = rng.choice([-1,1],size=(runs,4))
        shuffled += np.column_stack([ys[:,i]*ys[:,j] for i,j in PAIRS])
    values = {}
    for name,sums in [('own',own),('independent_donor',donor),('unpaired_diagnostic',shuffled)]:
        f = decode_graph(sums,n)
        risks = []
        for index in f:
            p = frames[int(index)]
            risks.append(1-p['u']-p['v']*math.exp(-4*GAMMA*n
                         -2*GAMMA*(HORIZON-n-p['duration'])*p['variance']))
        risks = np.array(risks)
        values[name] = dict(risk=float(risks.mean()),se=float(risks.std(ddof=1)/math.sqrt(runs)))
    return dict(seed=seed,runs=runs,records=n,values=values)

if __name__ == '__main__':
    out = dict(rows=[controls(s) for s in [77901,77902,77903]],
        scope='Same read counts/local primitive family; independent donor and erased-pairing source are diagnostic controls, not equal total apparatus preparation costs.',
        exact_two_code_memory_blind_risk=(1-math.exp(-8*.2))/4)
    (HERE/'CONTROLS.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
