"""Informed, deterministic rechecks of existing order and renewal examples.
No new theorem, long simulation, or blind certification. Standard library only.
"""
from fractions import Fraction as F
from itertools import permutations, product
import json
import math


def gates(bits, order, inverse=False):
    out = list(bits)
    for j in (reversed(order) if inverse else order):
        t, r = 2+3*(j-1), 4+3*(j-1)
        if inverse:
            out[0], out[t] = out[t], out[0]
            out[r] ^= out[0]
        else:
            out[r] ^= out[0]
            out[0], out[t] = out[t], out[0]
    return tuple(out)


def endpoint_law(order, errors):
    law = {}
    for z in product((0, 1), repeat=4):
        for noise in product((0, 1), repeat=3):
            weight = F(1, 16)
            for n, e in zip(noise, errors):
                weight *= e if n else 1-e
            bits = [z[0], z[0]]
            for j in range(3):
                bits += [z[j+1], z[j+1], noise[j]]
            out = gates(bits, order)
            obs = tuple(out[i] for i in (1, 3, 6, 9, 4, 7, 10))
            law[obs] = law.get(obs, F(0)) + weight
    assert sum(law.values()) == 1
    return {key:value for key,value in law.items() if value}


orders = list(permutations((1, 2, 3)))
errors = (F(1, 10), F(1, 5), F(3, 10))
laws = [endpoint_law(order, errors) for order in orders]
matrices = []
for order, law in zip(orders, laws):
    corr = [[sum(w*(-1)**(obs[i]+obs[4+j]) for obs,w in law.items()) for j in range(3)] for i in range(4)]
    predecessors = {order[0]:0, order[1]:order[0], order[2]:order[1]}
    assert corr == [[(1-2*errors[j])*int(i==predecessors[j+1]) for j in range(3)] for i in range(4)]
    matrices.append([[str(x) for x in row] for row in corr])
    outputs = set()
    for bits in product((0, 1), repeat=11):
        out = gates(bits, order)
        assert gates(out, order, inverse=True) == bits
        outputs.add(out)
    assert len(outputs) == 2048
assert len({tuple(sorted(law.items())) for law in laws}) == 6
unlabelled = []
for law in laws:
    ylaw = {}
    for obs,weight in law.items():
        ylaw[obs[4:]] = ylaw.get(obs[4:], F(0))+weight
    unlabelled.append(ylaw)
assert all(x == unlabelled[0] for x in unlabelled)
fair = [endpoint_law(order, (F(1,2),)*3) for order in orders]
assert all(x == fair[0] for x in fair)
ambiguous = [endpoint_law(order, (F(1,2), F(1,2), F(3,10))) for order in orders]
assert ambiguous[orders.index((1,3,2))] == ambiguous[orders.index((2,1,3))]
g, zeta, n = .4, .01, 3
trials = 1+math.floor(8/g**2*math.log(2*n*(n+1)/zeta))
failure = 2*n*(n+1)*math.exp(-trials*g*g/8)
assert trials == 390 and failure < zeta


def h(p):
    return -sum(t*math.log(t) for t in (p, 1-p) if t)


eps, p = .05, .12
q = p+(1-2*p)*eps
def joint_bank_entropy(error):
    probs = [.5*math.prod(error if c!=x else 1-error for c in bank)
             for x in (0,1) for bank in product((0,1),repeat=8)]
    assert abs(sum(probs)-1) < 1e-12
    return -sum(w*math.log(w) for w in probs if w)
increment = joint_bank_entropy(q)-joint_bank_entropy(eps)
assert abs(increment-8*(h(q)-h(eps))) < 1e-12
thermal = {}
for m in (1, 4, 16, 64, 256, 1024):
    grid = [q-(q-eps)*i/m for i in range(m+1)]
    heat = sum((a-b)*math.log((1-b)/b) for a,b in zip(grid,grid[1:]))
    kl = sum(a*math.log(a/b)+(1-a)*math.log((1-a)/(1-b)) for a,b in zip(grid,grid[1:]))
    assert abs(heat-(h(q)-h(eps))-kl) < 1e-12
    thermal[m] = heat
print(json.dumps(dict(scope=__doc__.splitlines()[0], orders_exactly_identified=6,
    reversible_basis_tests=6*2048, correlation_matrices=matrices,
    references_removed_order_law_equal=True, all_read_ports_fair_order_law_equal=True,
    two_fair_ports_ambiguity_confirmed=True, trials=trials, failure_bound=failure,
    joint_eight_register_entropy_increment=increment,
    entropy_increment_per_register=h(q)-h(eps), thermal_heat_per_register=thermal),indent=2))
