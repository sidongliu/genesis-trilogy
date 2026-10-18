"""IMP-W persistence law.

(1) Achievable rate: Kullback-Leibler rate between the reading process of a fixed matched command
    (binary symmetric hidden Markov chain: world flips w.p. d, reads = BSC(eta) of sigma*W)
    and i.i.d. fair coins (the law under the other axis hypothesis): D = ln2 - h(Y).
    Entropy rate computed by deterministic density evolution of the filter LLR on a grid.
(2) Upper bound, open loop (reads do not change the world, no actuator):
        per-read KL <= min{ -1/2 ln(1-nu^2), nu^4 c^2 / (2 (1-nu^2)^3 (1-c^2)) }.
    Deterministic closed-loop bound (any actuator, any disturbance):
        per-read KL <= -1/2 ln(1 - nu^2 mu^2),  mu = tanh(c artanh(nu)/(1-c)).
(3) Exact T-step KL between the two axis hypotheses for random adaptive policies (open loop, closed loop with
    feedback actuator, and with read disturbance), compared with the finite-T recursion bound.
Output: W2_persistence_law.json
"""
import json
import numpy as np
from math import log, atanh, tanh, sqrt, erf, exp

out = {}


def kl_bern_unif(x):
    # KL(Bern((1+x)/2) || Bern(1/2))
    p = 0.5 * (1 + x)
    q = 1 - p
    s = 0.0
    for v in (p, q):
        if v > 0:
            s += v * log(2 * v)
    return s


def hmm_kl_rate(nu, d, n_grid=6001, iters=4000, tol=1e-15):
    c = 1 - 2 * d
    L0 = 2 * atanh(nu)
    Lmax = L0 * c / (1 - c) + L0 + 1e-9
    Lmax = min(Lmax, 60.0)
    grid = np.linspace(-Lmax, Lmax, n_grid)
    h = grid[1] - grid[0]
    # density of predictive LLR ell (of sigma*W_t = +1) conditioned on sigma*W_t=+1, start at delta(0)
    dens = np.zeros(n_grid)
    dens[np.argmin(np.abs(grid))] = 1.0
    py = {+1: 0.5 * (1 + nu), -1: 0.5 * (1 - nu)}

    def fc(x):
        return 2 * np.arctanh(np.clip(c * np.tanh(x / 2), -1 + 1e-16, 1 - 1e-16))

    def deposit(target, vals, w):
        # linear interpolation of mass w at positions vals onto grid
        pos = (np.clip(vals, -Lmax, Lmax) + Lmax) / h
        i0 = np.floor(pos).astype(int)
        i0 = np.clip(i0, 0, n_grid - 2)
        f = pos - i0
        np.add.at(target, i0, w * (1 - f))
        np.add.at(target, i0 + 1, w * f)

    for it in range(iters):
        new = np.zeros(n_grid)
        for y in (+1, -1):
            v = fc(grid + y * L0)
            deposit(new, v, (1 - d) * py[y] * dens)
            deposit(new, -v, d * py[y] * dens)
        diff = np.abs(new - dens).sum()
        dens = new
        if diff < tol:
            break
    # entropy rate h = E[-ln P_pred(Y|ell)], given sigma W=+1 frame
    th = np.tanh(grid / 2)
    hrate = 0.0
    for y in (+1, -1):
        ppred = 0.5 * (1 + y * nu * th)
        hrate += np.sum(dens * py[y] * (-np.log(ppred)))
    return log(2) - hrate


def bound_open(nu, c):
    return min(-0.5 * log(1 - nu ** 2), nu ** 4 * c ** 2 / (2 * (1 - nu ** 2) ** 3 * (1 - c ** 2)))


def bound_closed(nu, c):
    mu = tanh(c * atanh(nu) / (1 - c))
    return -0.5 * log(1 - nu ** 2 * mu ** 2)


rows = []
for nu in [0.05, 0.1, 0.2, 0.4, 0.8]:
    for d in [0.2, 0.05, 0.01, 0.001]:
        c = 1 - 2 * d
        D = hmm_kl_rate(nu, d)
        lowsnr = nu ** 4 * c ** 2 / (2 * (1 - c ** 2))
        rows.append(dict(nu=nu, d=d, achievable=D, low_snr_formula=lowsnr, reference_grade=kl_bern_unif(nu),
                         bound_open=bound_open(nu, c), bound_closed=bound_closed(nu, c),
                         ratio_achievable_to_bound=D / bound_open(nu, c),
                         snr_ratio=nu ** 2 * c ** 2 / (1 - c ** 2)))
out['rates'] = rows

# ---------- (3) exact finite-T KL for random adaptive policies ----------
rng = np.random.default_rng(424242)


def make_policy(seed, mode):
    r = np.random.default_rng(seed)
    table = {}

    def prob1(hist):
        key = tuple(hist)
        if key not in table:
            if mode == 'random':
                table[key] = r.uniform(0.02, 0.98)
            elif mode == 'sticky':  # tends to repeat the command after a +1 read, switch after -1
                if not hist:
                    table[key] = 0.5
                else:
                    k, y = hist[-2], hist[-1]
                    table[key] = (0.9 if k == 1 else 0.1) if y == 1 else (0.1 if k == 1 else 0.9)
            elif mode == 'fixed0':
                table[key] = 0.0
        return table[key]
    return prob1


def law(S, policy, T, nu, d, De, act):
    """classical reduction; De = coherence factor of a mismatched read (1 = no disturbance)."""
    res = {}

    def rec(pw, hist, prob):
        t = len(hist) // 2
        if t == T:
            res[tuple(hist)] = res.get(tuple(hist), 0.0) + prob
            return
        p1 = policy(hist)
        for k, pk in ((0, 1 - p1), (1, p1)):
            if pk == 0:
                continue
            matched = (k == S)
            for y in (+1, -1):
                if matched:
                    pyw = {w: 0.5 * (1 + nu * y * w) for w in (+1, -1)}
                    py = pw * pyw[+1] + (1 - pw) * pyw[-1]
                    pw2 = pw * pyw[+1] / py
                else:
                    py = 0.5
                    e = 0.5 * (1 - De)
                    pw2 = (1 - e) * pw + e * (1 - pw)
                if act is not None and y == -1:
                    h, s = act
                    pw2 = (1 - h * s) * pw2 + h * s * (1 - pw2)
                pw3 = (1 - d) * pw2 + d * (1 - pw2)
                rec(pw3, hist + [k, y], prob * pk * py)
    rec(0.5, [], 1.0)
    return res


def kl(P, Q):
    return sum(p * log(p / Q[k]) for k, p in P.items() if p > 0)


def finite_T_bound(nu, c, T):
    # open-loop recursion: J_1 = 0; J_{t+1} <= c^2 (J_t + Cr); E m^2 <= 2 J_t ; case b: E ell^2/4 <= ...
    Cr = kl_bern_unif(nu)
    J = 0.0
    E2b = 0.0  # E[(ell/2)^2] for misspecified filter fed noise: <= c^2 (prev + atanh(nu)^2)
    tot = 0.0
    for t in range(1, T + 1):
        ma = min(1.0, 2 * J)
        mb = min(1.0, E2b)
        per = max(nu ** 2 * ma / (2 * (1 - nu ** 2)), nu ** 2 * mb / (2 * (1 - nu ** 2)))
        per = min(per, -0.5 * log(1 - nu ** 2))
        tot += per
        J = c ** 2 * (J + Cr)
        E2b = c ** 2 * (E2b + atanh(nu) ** 2)
    return tot


def closed_T_bound(nu, c, T):
    tot = 0.0
    Lbound = 0.0
    for t in range(1, T + 1):
        mu = tanh(Lbound / 2)
        tot += -0.5 * log(1 - nu ** 2 * mu ** 2)
        Lbound = c * (Lbound + 2 * atanh(nu))
    return tot


fin = []
T = 7
for nu in [0.3, 0.7]:
    for d in [0.02, 0.15]:
        c = 1 - 2 * d
        for setting, De, act in [('open', 1.0, None), ('disturb', exp(-0.5), None), ('feedback', 1.0, (1.0, 0.95)),
                                 ('feedback+disturb', exp(-0.5), (0.6, 0.9))]:
            worst_ratio_open = 0.0
            worst_ratio_closed = 0.0
            for mode in ['random', 'sticky', 'fixed0']:
                for sd in range(6 if mode == 'random' else 1):
                    pol = make_policy(5000 + sd, mode)
                    P0 = law(0, pol, T, nu, d, De, act)
                    P1 = law(1, pol, T, nu, d, De, act)
                    k01 = max(kl(P0, P1), kl(P1, P0))
                    worst_ratio_open = max(worst_ratio_open, k01 / finite_T_bound(nu, c, T))
                    worst_ratio_closed = max(worst_ratio_closed, k01 / closed_T_bound(nu, c, T))
            fin.append(dict(nu=nu, d=d, setting=setting, T=T, max_KL_over_openloop_bound=worst_ratio_open,
                            max_KL_over_closedloop_bound=worst_ratio_closed))
out['finite_T'] = fin

json.dump(out, open('W2_persistence_law.json', 'w'), indent=1)
for r in rows:
    print(r)
for f in fin:
    print(f)
