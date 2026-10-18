"""Exhaust every deterministic memoryless decoder; do not privilege a weak baseline."""
from pathlib import Path
import itertools,json
import numpy as np
from bridge_checks import damage_matrix
HERE=Path(__file__).resolve().parent
h=.05;eps=.1;T=damage_matrix(h);actions=np.array([0,1,2,4])
obs=list(itertools.product(range(2),repeat=3))
C=np.zeros((8,4,8,8))
for k,(par,sg,sm) in enumerate(obs):
    for a,act in enumerate(actions):
        for x,y in itertools.product(range(8),repeat=2):
            if y.bit_count()%2!=par:continue
            pg=1-eps if sg==((y>>1)&1) else eps
            pm=1-eps if sm==((y>>2)&1) else eps
            C[k,a,x,y^act]+=T[x,y]*pg*pm
best=1.;bestword=None;count=0
for word in itertools.product(range(4),repeat=8):
    P=C[np.arange(8),word].sum(axis=0)
    A=P.T-np.eye(8);A[-1]=1;b=np.zeros(8);b[-1]=1
    pi=np.linalg.solve(A,b)
    assert pi.min()>-1e-9 and abs(pi.sum()-1)<1e-10
    failure=1-pi[0]
    if failure<best:best=failure;bestword=word
    count+=1
result=dict(h=h,eps=eps,policies=count,best_failure=best,
    optimal_within='all 65536 deterministic memoryless maps from parity and two pilot bits; all use three reads per round',
    not_claimed='arbitrary randomized stationary policies or history-dependent optimum',
    observation_order=obs,actions=[int(actions[j]) for j in bestword])
(HERE/'FIXED_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
