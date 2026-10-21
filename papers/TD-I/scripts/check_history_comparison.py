"""Short analytic/numerical checks for F10; no sampled trajectories."""
from fractions import Fraction as F
from itertools import product
from math import exp, log


def h(p):
    return 0.0 if p in (0, 1) else -p * log(p) - (1-p) * log(1-p)


def net(e):
    return log(2) - h(e) - h(2*e*(1-e))


lo, hi = 0.0, 0.5
for _ in range(80):
    mid = (lo+hi)/2
    if net(mid) > 0:
        lo = mid
    else:
        hi = mid
# h(e) and h(2e(1-e)) strictly increase on (0,1/2), so this is the unique root.
print('unique mixed-port net root:', (lo+hi)/2)
print('net at .05:', net(.05))


def bayes_risk(k):
    flip, bias = F(1, 10000), F(1, 20)
    result = F(0)
    for word in product((0, 1), repeat=k):
        a = [F(1, 2), F(1, 2)]
        for t, y in enumerate(word):
            if t:
                a = [(1-flip)*a[0]+flip*a[1], flip*a[0]+(1-flip)*a[1]]
            a = [a[x]*(F(1, 2)+(bias if x == y else -bias)) for x in (0, 1)]
        result += min(a)
    return result


for k in (8, 10):
    exact = bayes_risk(k)
    lower = F(1, 2)*F(9, 10)**k
    upper = .1 + exp(-2*1001*.05**2)
    assert float(exact) >= float(lower) > upper
    print('last-k:', k, 'exact rational Bayes risk:', float(exact),
          'analytic lower:', float(lower), 'majority upper:', upper)
