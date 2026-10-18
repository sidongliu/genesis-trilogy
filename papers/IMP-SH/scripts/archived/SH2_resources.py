"""IMP-SH resource laws.

 (1) Additive cost along a path. Anchor + k relational links, binary frames, instrument error eta.
     Remote excess error over the known-frame value (1-nu)/2:
         E = (nu/2) (1 - (1-2 q_{n0}(eta)) prod_j (1-2 q_{nj}(eps_R)))
     Minimal fixed-allocation budget (reads: anchor 1 each, relational 2 each) for E <= delta, by search over odd
     n0 and a common odd n_R (an upper bound on the optimum; lower bound from max_j q_j <= delta/nu).
     Compared with the leading law  ln(1/delta) (1/C_A + 2k/C_R),  C_A = -1/2 ln(1-nu^2), C_R = -1/2 ln(1-nu^4).
 (2) Weak-coupling scaling of the two kinds of record: reads per nat of Chernoff exponent.
 (3) Branching networks of relational records: b-ary tree of depth L, anchors exact at the leaves, each link
     relation estimated from m relational records (link error eps = q_m(eps_R)). Bayes error for the root frame by
     deterministic density evolution of the belief-propagation message (LLR histograms). Chain (b=1) for contrast.
     Threshold (Evans-Kenyon-Peres-Schulman 2000): bounded away from 1/2 iff b (1-2 eps)^2 > 1.
Output: SH2_resources.json
"""
import json
import numpy as np
from math import lgamma, log, exp, log1p, sqrt

out = {}


def q_exact(n, e):
    """Bayes error for a binary sign from n reads with flip prob e (ties split)."""
    if n == 0:
        return 0.5
    tot = 0.0
    for i in range(n + 1):
        lb = lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1)
        a = lb + i * log(1 - e) + (n - i) * log(e)
        b = lb + i * log(e) + (n - i) * log(1 - e)
        tot += exp(min(a, b))
    return 0.5 * tot


def excess(n0, nR, k, eta):
    nu = 1 - 2 * eta
    eR = 2 * eta * (1 - eta)
    return nu / 2 * (1 - (1 - 2 * q_exact(n0, eta)) * (1 - 2 * q_exact(nR, eR)) ** k)


def min_budget(delta, k, eta, nmax=4000):
    best = None
    nu = 1 - 2 * eta
    eR = 2 * eta * (1 - eta)
    # precompute
    qa = {n: q_exact(n, eta) for n in range(1, nmax, 2)}
    qr = {}
    nR = 1
    while nR < nmax:
        qr[nR] = q_exact(nR, eR)
        nR += 2
    for nR, qR in qr.items():
        fac = (1 - 2 * qR) ** k
        if nu / 2 * (1 - fac) > delta:
            continue
        # smallest odd n0 meeting target
        for n0, qA in qa.items():
            if nu / 2 * (1 - (1 - 2 * qA) * fac) <= delta:
                cost = n0 + 2 * k * nR
                if best is None or cost < best[0]:
                    best = (cost, n0, nR)
                break
    return best


rows = []
for eta in [0.1, 0.3]:
    nu = 1 - 2 * eta
    CA = -0.5 * log(1 - nu ** 2)
    CR = -0.5 * log(1 - nu ** 4)
    for k in [1, 2, 4]:
        for delta in [1e-2, 1e-4, 1e-6]:
            b = min_budget(delta, k, eta)
            lead = log(1 / delta) * (1 / CA + 2 * k / CR)
            rows.append(dict(eta=eta, k=k, delta=delta, budget=b[0], n_anchor=b[1], n_rel=b[2], leading=lead,
                             ratio=b[0] / lead))
out['path_budget'] = rows

scal = []
for nu in [0.8, 0.4, 0.2, 0.1, 0.05]:
    CA = -0.5 * log(1 - nu ** 2)
    CR = -0.5 * log(1 - nu ** 4)
    scal.append(dict(nu=nu, anchor_reads_per_nat=1 / CA, relational_reads_per_nat=2 / CR,
                     nu2_anchor=nu ** 2 / CA, nu4_relational=nu ** 4 * 2 / CR))
out['weak_coupling'] = scal

# ---------------- (3) trees ----------------
Lmax = 40.0
h = 0.02
grid = np.arange(-Lmax, Lmax + h / 2, h)
n = len(grid)
zero = n // 2


def to_hist(vals, w):
    H = np.zeros(n)
    pos = (np.clip(vals, -Lmax, Lmax) + Lmax) / h
    i0 = np.clip(np.floor(pos).astype(int), 0, n - 2)
    f = pos - i0
    np.add.at(H, i0, w * (1 - f))
    np.add.at(H, i0 + 1, w * f)
    return H


def edge(H, eps):
    lam = 1 - 2 * eps
    v = 2 * np.arctanh(np.clip(lam * np.tanh(grid / 2), -1 + 1e-15, 1 - 1e-15))
    return to_hist(v, (1 - eps) * H) + to_hist(-v, eps * H)


def conv_sum(H1, H2):
    C = np.convolve(H1, H2)  # index offset: sum of positions
    # positions: grid[i]+grid[j] -> index i+j - zero  (since grid[zero]=0)
    idx = np.arange(len(C)) - zero
    out = np.zeros(n)
    lo = np.clip(idx, 0, n - 1)
    np.add.at(out, lo, C)
    return out


def root_error(b, L, eps):
    # leaves exact: message about leaf itself = +Lmax (certain); pass through edge
    H = np.zeros(n)
    H[-1] = 1.0
    errs = []
    for ell in range(L):
        V = edge(H, eps)
        U = V.copy()
        for _ in range(b - 1):
            U = conv_sum(U, V)
        H = U / U.sum()  # renormalize: removes floating drift that b-fold convolution would amplify
        err = H[:zero].sum() + 0.5 * H[zero]
        errs.append(float(err))
    return errs


eta = 0.1
eR = 2 * eta * (1 - eta)
tree = []
for b in [1, 2, 3]:
    for m in [1, 3, 5]:
        eps = q_exact(m, eR)
        errs = root_error(b, 40, eps)
        tree.append(dict(b=b, m=m, link_error=eps, b_lambda2=b * (1 - 2 * eps) ** 2,
                         error_by_depth=[round(e, 6) for e in errs]))
out['trees'] = tree

json.dump(out, open('SH2_resources.json', 'w'), indent=1)
for r in rows:
    print(r)
for s in scal:
    print(s)
for t in tree:
    print(t['b'], t['m'], round(t['link_error'], 5), round(t['b_lambda2'], 4), [t['error_by_depth'][i] for i in (0, 4, 9, 19, 39)])
