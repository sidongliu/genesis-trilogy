"""Actual retained body with exact two-step Bayes action, not an infinite-horizon optimizer."""
from pathlib import Path
import itertools,json
import numpy as np
from bridge_checks import damage_matrix
HERE=Path(__file__).resolve().parent
h=.05;eps=.1;T=damage_matrix(h);idx=np.arange(8);opts=np.array([0,1,2,4])
parities=np.array([x.bit_count()%2 for x in idx])
observations=list(itertools.product(range(2),repeat=3))
L=np.array([[(parities[x]==p)*(1-eps if ((x>>1)&1)==g else eps)*
    (1-eps if ((x>>2)&1)==m else eps) for x in idx] for p,g,m in observations])
future=[]
for action in opts:
    # q is BEFORE current repair: next predictor is q_x T_(x xor a,y).
    M=T[idx^action]
    future.append((M[:,None,opts]*L[:,opts][None,:,:]).reshape(8,32))
future=np.array(future)

def run(seed,n=5000,steps=700,burn=250):
    rng=np.random.default_rng(seed);x=np.zeros(n,int);q=np.zeros((n,8));q[:,0]=1
    failure=np.zeros(n);pulses=np.zeros(n)
    for t in range(steps):
        fault=((rng.random((n,3))<h)*(1<<np.arange(3))).sum(axis=1);x^=fault
        sg=((x>>1)&1)^(rng.random(n)<eps);sm=((x>>2)&1)^(rng.random(n)<eps)
        o=4*parities[x]+2*sg+sm;q=(q@T)*L[o];q/=q.sum(axis=1,keepdims=True)
        scores=q[:,opts].copy()
        for k in range(4):scores[:,k]+=(q@future[k]).reshape(n,8,4).max(axis=2).sum(axis=1)
        action=opts[np.argmax(scores,axis=1)]
        x^=action;q=np.take_along_axis(q,idx[None,:]^action[:,None],axis=1)
        if t>=burn:failure+=(x!=0);pulses+=(action!=0)
    failure/=steps-burn;pulses/=steps-burn
    return dict(seed=seed,trajectories=n,steps=steps,burn=burn,
        failure=float(failure.mean()),se=float(failure.std(ddof=1)/np.sqrt(n)),
        repair_rate=float(pulses.mean()),reads_per_round=3,
        objective='exact sum of current and next restoration success at each retained posterior',
        scope='receding two-step policy, not infinite-horizon optimality; simulated posterior arithmetic binary64')
if __name__=='__main__':
    out=dict(h=h,eps=eps,blocks=[run(seed) for seed in [91101,91102,91103]])
    (HERE/'LOOKAHEAD.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
