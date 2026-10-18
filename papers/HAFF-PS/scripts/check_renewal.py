"""Check the existing partial-reset entropy inequality, not a new theorem."""
import itertools
import json
import math
from pathlib import Path
import numpy as np

def entropy(rho):
    values=np.linalg.eigvalsh(rho)
    assert values.min()>-1e-11
    return float(-sum(v*math.log(v) for v in values if v>1e-14))
def partial(rho,keep):
    array=rho.reshape((2,)*6);dims=[2,2,2]
    for axis in reversed(range(3)):
        if axis not in keep:
            array=np.trace(array,axis1=axis,axis2=axis+len(dims));dims.pop(axis)
    return array.reshape(math.prod(dims),math.prod(dims))

rng=np.random.default_rng(20261017);minimum=math.inf
for case in range(100):
    a=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8))
    theta=a@a.conj().T;theta/=np.trace(theta)
    xc=partial(theta,[0,2]);replacement=np.zeros((8,8),complex)
    for x,m,c,xx,mm,cc in itertools.product(range(2),repeat=6):
        if m==mm:replacement[4*x+2*m+c,4*xx+2*mm+cc]=xc[2*x+c,2*xx+cc]/2
    mutual=entropy(partial(theta,[1]))+entropy(partial(theta,[0]))-entropy(partial(theta,[0,1]))
    for lam in (.01,.2,.7,1.):
        noisy=(1-lam)*theta+lam*replacement
        slack=entropy(noisy)-entropy(theta)-lam*mutual
        assert slack>=-1e-11
        minimum=min(minimum,slack)
h=lambda p:-p*math.log(p)-(1-p)*math.log(1-p)
bank=8*(h(.12+(1-2*.12)*.05)-h(.05))
assert abs(bank-1.9025859874)<1e-10
# One fair copy: maximally mixed M still carries I(M:X)=ln 2.
fair=np.diag([.5,0,0,.5]);mixed=np.eye(4)/4
lam=.2
assert entropy((1-lam)*fair+lam*mixed)-entropy(fair)>=lam*math.log(2)
out=dict(quantum_full_rank_targets=100,partial_reset_strengths=4,
         minimum_entropy_increase_minus_lambda_mutual_information=minimum,
         eight_copy_renewal_entropy_nats=bank,
         fair_copy_marginal_maximally_mixed_with_relation=True,
         scope='Finite numerical checks of the existing entropy lower bound. Complete Gibbs/energy proof retained; no cosmic lifetime, autonomous restoration or universal-body theorem inferred.')
target=Path(__file__).parent/'this_round';target.mkdir(exist_ok=True)
(target/'RENEWAL_CHECK.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
