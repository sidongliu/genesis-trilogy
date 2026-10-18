"""Rational stationary cross-check and finite-horizon source/read resources.

Finite-horizon compilation is a proof in DERIVATION, not a large matrix simulation.
"""
from pathlib import Path
from fractions import Fraction as F
import itertools,json,math
HERE=Path(__file__).resolve().parent
h=F(1,20);eps=F(1,10)
fixed=json.loads((HERE/'FIXED_AUDIT.json').read_text())
obs=list(itertools.product(range(2),repeat=3));actions=fixed['actions']
P=[[F(0) for _ in range(8)] for _ in range(8)]
for x,y in itertools.product(range(8),repeat=2):
    damage=h**(x^y).bit_count()*(1-h)**(3-(x^y).bit_count())
    for o,a in zip(obs,actions):
        if y.bit_count()%2!=o[0]:continue
        L=(1-eps if o[1]==((y>>1)&1) else eps)*(1-eps if o[2]==((y>>2)&1) else eps)
        P[x][y^a]+=damage*L
assert all(sum(row)==1 for row in P)
A=[[P[j][i]-F(i==j) for j in range(8)]+[F(0)] for i in range(8)]
A[-1]=[F(1)]*8+[F(1)]
for k in range(8):
    pivot=next(j for j in range(k,8) if A[j][k]);A[k],A[pivot]=A[pivot],A[k]
    d=A[k][k];A[k]=[x/d for x in A[k]]
    for j in range(8):
        if j!=k:
            d=A[j][k];A[j]=[v-d*w for v,w in zip(A[j],A[k])]
pi=[row[-1] for row in A];failure=1-pi[0]
assert all(x>0 for x in pi) and sum(pi)==1
assert all(sum(pi[j]*P[j][i] for j in range(8))==pi[i] for i in range(8))
assert abs(float(failure)-fixed['best_failure'])<1e-14
rows=json.loads((HERE/'AUDIT.json').read_text())['exact_three_rounds']
Q0=math.sin(.7)**2*(1/(1+math.exp(1/1.4))-1/(1+math.exp(1/.7)))
pulses=sum(F(r['repair_probability']) for r in rows)
out=dict(memoryless_stationary_failure=str(failure),failure_float=float(failure),
    stationary_distribution=[str(p) for p in pi],
    first_three_expected_repairs=str(pulses),first_three_total_cold_gain=float(pulses)*Q0,
    gain_per_activated_contact=Q0,
    horizon_resources=[dict(horizon=H,reads=3*H,fault_ancillas=3*H,
        thermal_cells=2*H,bare_reservoir_cutoff=2*H,
        final_weight_bits_each=1+math.ceil(H*math.log2(800000)),
        weights_saved_bit_upper=8*sum(1+math.ceil(t*math.log2(800000)) for t in range(H+1)),
        record_and_action_bits=5*H) for H in [3,100,700]],
    scope='Exact rational stationary law for the numerically best enumerated deterministic map; finite-horizon implementation resources, not a cyclic or fixed-capacity infinite apparatus.')
(HERE/'EXACT_HORIZON.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
