"""IMP-SH structure theorems: exact finite checks.

 (1) Torsor theorem: every Latin square of order 3 and 4 whose row permutations are closed under composition
     has a row-permutation set that is a regular permutation group (Z3; Z4 or Z2xZ2); count them.
 (2) Chains over Z2, Z3 and S3: exact remote posterior by enumeration equals the convolution of link posteriors;
     for S3 the 2-dim irrep of the remote posterior equals the ordered matrix product of link Fourier matrices.
 (3) All-or-nothing: removing any single history leaves the remote frame independent of the rest.
 (4) Bottleneck: I(B; H_0..H_k) <= min_j I(c_j; H_j) for random record channels.
 (5) Galois law for networks: with noiseless relations on a path and anchors revealing cosets K_v x_v,
     the functions of a remote frame fixed by the records are exactly the K-invariant ones, K = cap K_v.
Deterministic (fixed seed). Output: SH1_structure.json
"""
import itertools
import json
import numpy as np
from math import log

rng = np.random.default_rng(777)
out = {}

# ---------------- (1) Latin squares ----------------

def latin_squares(n):
    rows = list(itertools.permutations(range(n)))
    res = []
    def rec(sq):
        if len(sq) == n:
            res.append(tuple(sq))
            return
        for r in rows:
            if all(all(r[i] != s[i] for i in range(n)) for s in sq):
                rec(sq + [r])
    rec([])
    return res


def compose(p, q):  # (p o q)(x) = p(q(x))
    return tuple(p[q[x]] for x in range(len(p)))


lat = {}
for n in (3, 4):
    sqs = latin_squares(n)
    # square as transport tau(x, r) = row_r[x]; row permutations = columns? use rows r -> permutation x -> tau(x,r)
    closed = 0
    regular_group = 0
    iso = {}
    for sq in sqs:
        perms = set(sq)
        if all(compose(p, q) in perms for p in perms for q in perms):
            closed += 1
            # regular: for each x,y exactly one p with p(x)=y (Latin property gives it)
            ok = all(sum(1 for p in perms if p[x] == y) == 1 for x in range(n) for y in range(n))
            ident = tuple(range(n)) in perms
            if ok and ident:
                regular_group += 1
                # group type by element orders
                def order(p):
                    k, q = 1, p
                    while q != tuple(range(n)):
                        q = compose(p, q)
                        k += 1
                    return k
                sig = tuple(sorted(order(p) for p in perms))
                iso[str(sig)] = iso.get(str(sig), 0) + 1
    lat[n] = dict(latin_squares=len(sqs), closed_under_composition=closed, regular_groups=regular_group, order_signatures=iso)
out['torsor'] = lat

# ---------------- groups ----------------

def group_Zn(n):
    els = list(range(n))
    mul = lambda a, b: (a + b) % n
    return els, mul


S3 = list(itertools.permutations(range(3)))
mulS3 = lambda a, b: compose(a, b)

# 2-dim irrep of S3 via action on the plane x+y+z=0
B = np.array([[1, -1, 0], [1, 1, -2]], dtype=float)
B[0] /= np.sqrt(2)
B[1] /= np.sqrt(6)

def perm_matrix(p):
    M = np.zeros((3, 3))
    for i in range(3):
        M[p[i], i] = 1
    return M

def rho2(p):
    return B @ perm_matrix(p) @ B.T


def rand_dist(m):
    v = rng.random(m) ** 3
    return v / v.sum()


def chain_check(els, mul, k, irrep=None):
    m = len(els)
    idx = {e: i for i, e in enumerate(els)}
    posts = [rand_dist(m) for _ in range(k + 1)]
    # exact remote posterior by enumeration (independent link posteriors)
    remote = np.zeros(m)
    for tup in itertools.product(range(m), repeat=k + 1):
        p = 1.0
        g = els[tup[0]]
        p *= posts[0][tup[0]]
        for j in range(1, k + 1):
            g = mul(g, els[tup[j]])
            p *= posts[j][tup[j]]
        remote[idx[g]] += p
    # convolution
    conv = posts[0].copy()
    for j in range(1, k + 1):
        new = np.zeros(m)
        for a in range(m):
            for b in range(m):
                new[idx[mul(els[a], els[b])]] += conv[a] * posts[j][b]
        conv = new
    res = dict(conv_err=float(np.max(np.abs(conv - remote))))
    if irrep is not None:
        F = lambda dist: sum(dist[i] * irrep(els[i]) for i in range(m))
        prod = F(posts[0])
        for j in range(1, k + 1):
            prod = prod @ F(posts[j])
        res['fourier_err'] = float(np.max(np.abs(prod - F(remote))))
        rev = F(posts[k])
        for j in range(k - 1, -1, -1):
            rev = rev @ F(posts[j])
        res['reversed_order_err'] = float(np.max(np.abs(rev - F(remote))))
        nrm = [np.linalg.norm(F(p), 2) for p in posts]
        res['norm_submult'] = bool(np.linalg.norm(F(remote), 2) <= np.prod(nrm) + 1e-12)
    # all-or-nothing: replace any one posterior by uniform
    aon = 0.0
    for j in range(k + 1):
        pp = [p.copy() for p in posts]
        pp[j] = np.ones(m) / m
        conv = pp[0].copy()
        for jj in range(1, k + 1):
            new = np.zeros(m)
            for a in range(m):
                for b in range(m):
                    new[idx[mul(els[a], els[b])]] += conv[a] * pp[jj][b]
            conv = new
        aon = max(aon, float(np.max(np.abs(conv - 1.0 / m))))
    res['all_or_nothing_dev'] = aon
    return res

chains = {}
Z2 = group_Zn(2)
Z3 = group_Zn(3)
chains['Z2_k3'] = chain_check(*Z2, 3, irrep=lambda a: np.array([[(-1) ** a]]))
chains['Z3_k3'] = chain_check(*Z3, 3, irrep=lambda a: np.array([[np.exp(2j * np.pi * a / 3)]]))
chains['S3_k2'] = chain_check(S3, mulS3, 2, irrep=rho2)
chains['S3_k3'] = chain_check(S3, mulS3, 3, irrep=rho2)
out['chains'] = chains

# ---------------- (4) bottleneck ----------------

def mutual_info(joint):
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log(joint[nz] / (px @ py)[nz])))


def bottleneck_trial(els, mul, k, nrec=3):
    m = len(els)
    idx = {e: i for i, e in enumerate(els)}
    chans = [np.array([rand_dist(nrec) for _ in range(m)]) for _ in range(k + 1)]  # P(r | latent)
    # joint of (B, r_0..r_k)
    shape = [m] + [nrec] * (k + 1)
    J = np.zeros(shape)
    for tup in itertools.product(range(m), repeat=k + 1):
        g = els[tup[0]]
        for j in range(1, k + 1):
            g = mul(g, els[tup[j]])
        pr = (1.0 / m) ** (k + 1)
        # outer product of record laws
        rec = chans[0][tup[0]]
        for j in range(1, k + 1):
            rec = np.multiply.outer(rec, chans[j][tup[j]])
        J[idx[g]] += pr * rec
    IB = mutual_info(J.reshape(m, -1))
    Ilinks = [mutual_info(chans[j] / m) for j in range(k + 1)]
    return IB, Ilinks

bt = []
worst = 0.0
for trial in range(40):
    els, mul = (Z2 if trial % 3 == 0 else (Z3 if trial % 3 == 1 else (S3, mulS3)))
    k = 2
    IB, Il = bottleneck_trial(els, mul, k)
    worst = max(worst, IB / min(Il))
    if trial < 6:
        bt.append(dict(group=len(els), I_remote=IB, I_links=Il))
out['bottleneck'] = dict(examples=bt, max_ratio_I_remote_over_min_link=worst)

# ---------------- (5) Galois law on a path ----------------

def subgroups_S3():
    e = (0, 1, 2)
    subs = [[e], [e, (1, 0, 2)], [e, (2, 1, 0)], [e, (0, 2, 1)], [e, (1, 2, 0), (2, 0, 1)], S3]
    return subs


def galois_check():
    results = []
    subs = subgroups_S3()
    els = S3
    for K1 in subs:
        for K2 in subs:
            # path v0 - v1 - v2 (remote r = v2); anchors at v0 (K1) and v1 (K2); noiseless relations
            # true config x = (x0, x1, x2); records: c01 = x0^-1 x1, c12 = x1^-1 x2, cosets K1 x0, K2 x1
            inv = lambda p: tuple(sorted(range(3), key=lambda i: p[i]))
            def coset(K, x):
                return frozenset(compose(k, x) for k in K)
            def records(x):
                x0, x1, x2 = x
                return (compose(inv(x0), x1), compose(inv(x1), x2), coset(K1, x0), coset(K2, x1))
            K = [g for g in els if g in K1 and g in K2]
            mismatch = 0
            for x in itertools.product(els, repeat=3):
                rec = records(x)
                # set of remote frames consistent with records
                cons = set(y[2] for y in itertools.product(els, repeat=3) if records(y) == rec)
                orbit = set(compose(k, x[2]) for k in K)
                if cons != orbit:
                    mismatch += 1
            results.append(dict(K1=len(K1), K2=len(K2), K=len(K), mismatches=mismatch))
    return results

gal = galois_check()
out['galois'] = dict(cases=len(gal), total_mismatches=sum(r['mismatches'] for r in gal), detail=gal)

json.dump(out, open('SH1_structure.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != 'galois'}, indent=1, default=str))
print('galois cases', out['galois']['cases'], 'mismatches', out['galois']['total_mismatches'])
