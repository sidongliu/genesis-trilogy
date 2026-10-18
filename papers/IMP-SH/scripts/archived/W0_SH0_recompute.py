"""Recompute the numbers already printed in IMP-W and IMP-SH (current working copies).

Deterministic; exact rational arithmetic where the papers claim exact values.
Output: W0_SH0_recompute.json
"""
import json
from fractions import Fraction as F
from math import comb, log2, sqrt

out = {}

# ---------------- IMP-W ----------------
eta = F(1, 10)
nu = 1 - 2 * eta


def qW(n):
    return F(1, 2) * sum(min(comb(n, k) * (1 - eta) ** k * eta ** (n - k), comb(n, k) * F(1, 2 ** n)) for k in range(n + 1))


def h2(x):
    x = float(x)
    if x <= 0 or x >= 1:
        return 0.0
    return -x * log2(x) - (1 - x) * log2(1 - x)


tab1 = []
for n in [0, 2, 4, 8, 16, 32]:
    q = qW(n)
    R = eta + (F(1, 2) - eta) * q
    r = (R - eta) / (F(1, 2) - eta)
    info = 1 - h2(r)
    tab1.append(dict(n=n, q=float(q), R=float(R), info=info))
out['W_table1'] = tab1
out['W_q8'] = str(qW(8))
out['W_q16'] = str(qW(16))
out['W_q32'] = float(qW(32))


def post(n, k):
    return F(9 ** k, 9 ** k + 5 ** n)


def sequential(delta, N):
    # forward enumeration with conditional weights w0 (S=0), w1 (S=1)
    active = {(0, 0): (F(1), F(1))}
    term = {}
    p = (1 - eta, F(1, 2))
    while active:
        new = {}
        for (n, k), (w0, w1) in active.items():
            pn = post(n, k)
            q = min(pn, 1 - pn)
            if q <= delta or n == N:
                a, b = term.get((n, k), (F(0), F(0)))
                term[(n, k)] = (a + w0, b + w1)
                continue
            for (nk, f0, f1) in [((n + 1, k + 1), p[0], p[1]), ((n + 1, k), 1 - p[0], 1 - p[1])]:
                a, b = new.get(nk, (F(0), F(0)))
                new[nk] = (a + w0 * f0, b + w1 * f1)
        active = new
    ET = F(1, 2) * sum(n * (w0 + w1) for (n, k), (w0, w1) in term.items())
    # interface error: weight of instrument not selected
    qint = F(0)
    capmiss = F(0)
    u1 = F(0)
    for (n, k), (w0, w1) in term.items():
        pn = post(n, k)
        a = 0 if pn >= F(1, 2) else 1
        qint += F(1, 2) * (w1 if a == 0 else w0)
        if a == 1:
            u1 += F(1, 2) * (w0 + w1)
        if min(pn, 1 - pn) > delta:
            capmiss += F(1, 2) * (w0 + w1)
    R = eta + (F(1, 2) - eta) * qint
    return dict(delta=float(delta), N=N, ET=float(ET), world_error=float(R), cap_without_target=float(capmiss),
                interface_error=float(qint), U1_rate=float(u1))


out['W_table2'] = [sequential(F(5, 100), 32), sequential(F(2, 100), 32)]
# n=4 example
out['W_n4'] = {k: float(eta + (F(1, 2) - eta) * min(post(4, k), 1 - post(4, k))) for k in (3, 4)}
out['W_rot_uncal'] = (1 - float(nu) / sqrt(2)) / 2
out['W_bits'] = dict(states=(33 * 34) // 2, max_bits=max((9 ** 32 + 5 ** 32).bit_length(), (9 ** 32).bit_length()))

# ---------------- IMP-SH ----------------
eR = 2 * eta * (1 - eta)


def qq(j, e):
    return F(1, 2) * sum(min(comb(j, i) * (1 - e) ** i * e ** (j - i), comb(j, i) * e ** i * (1 - e) ** (j - i)) for i in range(j + 1))


def Rnm(n, m):
    return F(1, 2) - nu / 2 * (1 - 2 * qq(n, eta)) * (1 - 2 * qq(m, eR))


out['SH_table1'] = [dict(n=n, reads=3 * n, qA=float(qq(n, eta)), qC=float(qq(n, eR)), R=float(Rnm(n, n))) for n in [0, 1, 3, 5, 9]]
alloc = []
for b in [3, 6, 9, 12, 18, 24, 32]:
    best = None
    for m in range(0, b // 2 + 1):
        for n in range(0, b - 2 * m + 1):
            R = Rnm(n, m)
            key = (R, n + 2 * m)
            if best is None or key < best[0]:
                best = (key, n, m)
    (R, used), n, m = best
    alloc.append(dict(b=b, n=n, m=m, used=used, R=float(R)))
out['SH_table2'] = alloc
out['SH_R11'] = float((1 - nu ** 4) / 2)
a = F(364, 365)
out['SH_retention'] = dict(R1=float((1 - nu * F(8, 10) * F(64, 100)) / 2), R2=float((1 - nu * a * F(64, 100)) / 2))
R33 = Rnm(3, 3)
out['SH_stale'] = dict(blind_reversal=float(F(1, 2) + (F(1, 2) - R33)), corrected=float(R33))

json.dump(out, open('W0_SH0_recompute.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
