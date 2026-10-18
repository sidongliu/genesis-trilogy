"""Exact enumeration check of the tree density evolution in SH2_resources.py (b=2,3; small depth; leaves exact).
Output: SH2b_tree_exact.json"""
import itertools, json
from math import log, atanh, tanh
out = []
def bp_llr(depth, b, flips, eps, pos=[0]):
    # returns LLR about this node given subtree; flips consumed in DFS order
    if depth == 0:
        return float('inf')
    lam = 1 - 2 * eps
    tot = 0.0
    for _ in range(b):
        f = flips[pos[0]]; pos[0] += 1
        child = bp_llr(depth - 1, b, flips, eps, pos)
        # child's observed frame relative: message about parent
        if child == float('inf'):
            m = log((1 - eps) / eps)
        else:
            m = 2 * atanh(lam * tanh(child / 2))
        tot += -m if f else m
    return tot
for b, depth in [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)]:
    for eps in [0.18, 0.0855359999999999]:
        nedges = sum(b ** l for l in range(1, depth + 1))
        err = 0.0
        for fl in itertools.product((0, 1), repeat=nedges):
            p = 1.0
            for f in fl:
                p *= eps if f else (1 - eps)
            # flips along edges: a leaf's observed value is product of flips on its path; BP uses per-edge messages
            # with the edge flip applied to the message from the child subtree
            L = bp_llr(depth, b, fl, eps, [0])
            err += p * (1.0 if L < -1e-12 else (0.5 if abs(L) <= 1e-12 else 0.0))
        out.append(dict(b=b, depth=depth, eps=eps, exact_error=err))
json.dump(out, open('SH2b_tree_exact.json', 'w'), indent=1)
for o in out: print(o)
