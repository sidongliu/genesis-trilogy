"""IMP-W new Section: pointer-coupled reader on a persistent world.

Checks
 (a) Gaussian pointer -> two-outcome instrument: nu = erf(g/sqrt2), coherence factor D = exp(-g^2/2)
     (numerical quadrature of the pointer integrals).
 (b) Lüders/disturbance bound: any instrument with effects (I +- nu X)/2 leaves the trace distance of the
     outputs for |0>,|1> at most sqrt(1-nu^2); Lüders attains it; random instruments respect it.
 (c) Exact record laws of the quantum model (world qubit, Z-dephasing environment, flips, pointer reads,
     optional feedback actuator) for random adaptive policies:
       - sign gauge (sigma -> -sigma): identical laws;
       - dispatch gauge (S, pi) -> (1-S, swap o pi): identical laws;
       - non-gauge pair (S -> 1-S at fixed pi): laws differ;
       - classical reduction (matched = BSC of sigma*W, mismatched = fair coin + extra flip (1-D)/2): identical.
 (d) Moment identification: lag-1 and lag-2 correlations of reads with the same command.
Deterministic: numpy RNG with fixed seeds. Output: W1_pointer_gauge.json
"""
import json
import itertools
import numpy as np
from math import erf, sqrt, exp, pi

rng = np.random.default_rng(20261007)
out = {}

# ---------------- (a) pointer integrals ----------------
x = np.linspace(-40, 40, 400001)
dx = x[1] - x[0]
pa = []
for g in [0.3, 1.0, 2.0]:
    Delta = 1.0
    a = g * Delta
    psi = lambda u: (2 * pi * Delta ** 2) ** (-0.25) * np.exp(-u ** 2 / (4 * Delta ** 2))
    pos = x > 0
    p_plus = np.sum(np.abs(psi(x[pos] - a)) ** 2) * dx
    coh_half = np.sum(psi(x[pos] - a) * psi(x[pos] + a)) * dx
    nu_num = 2 * p_plus - 1
    pa.append(dict(g=g, nu_quad=nu_num, nu_erf=erf(g / sqrt(2)), D_quad=2 * coh_half, D_formula=exp(-g * g / 2),
                   luders_bound=sqrt(1 - erf(g / sqrt(2)) ** 2)))
out['a_pointer'] = pa
gs = np.linspace(1e-3, 12, 120001)
from math import erfc
# compare in logs, with 1-erf^2 = erfc*(2-erfc) to avoid cancellation
lg = np.array([0.5 * np.log(erfc(v / sqrt(2)) * (2 - erfc(v / sqrt(2)))) for v in gs]) - (-gs ** 2 / 2)
out['a_pointer_below_luders'] = dict(g_range=[1e-3, 12], min_log_ratio=float(lg.min()), all_positive=bool((lg > 0).all()))

# ---------------- (b) disturbance bound ----------------
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def sqrtm_psd(A):
    w, V = np.linalg.eigh(A)
    return V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.conj().T


def random_channel_kraus(d_in=2, d_out=2, r=3):
    G = rng.normal(size=(r * d_out, d_in)) + 1j * rng.normal(size=(r * d_out, d_in))
    Q, _ = np.linalg.qr(G)
    return [Q[i * d_out:(i + 1) * d_out, :] for i in range(r)]


def apply(K, rho):
    return sum(k @ rho @ k.conj().T for k in K)


def tracenorm(A):
    return np.sum(np.abs(np.linalg.eigvalsh((A + A.conj().T) / 2)))


worst = 0.0
lud = []
for nu in [0.1, 0.5, 0.8, 0.95]:
    E = [(I2 + y * nu * X) / 2 for y in (+1, -1)]
    S = [sqrtm_psd(e) for e in E]
    r0 = np.diag([1, 0]).astype(complex)
    r1 = np.diag([0, 1]).astype(complex)
    # Lüders
    o0 = sum(s @ r0 @ s for s in S)
    o1 = sum(s @ r1 @ s for s in S)
    lud.append(dict(nu=nu, luders_td=0.5 * tracenorm(o0 - o1), bound=sqrt(1 - nu ** 2)))
    for _ in range(300):
        chans = [random_channel_kraus() for _ in (0, 1)]
        o0 = sum(apply(chans[i], S[i] @ r0 @ S[i]) for i in range(2))
        o1 = sum(apply(chans[i], S[i] @ r1 @ S[i]) for i in range(2))
        worst = max(worst, 0.5 * tracenorm(o0 - o1) / sqrt(1 - nu ** 2))
out['b_luders'] = lud
out['b_random_max_ratio_to_bound'] = worst

# ---------------- (c) exact record laws ----------------
U1 = np.cos(pi / 4) * I2 - 1j * np.sin(pi / 4) * Y  # exp(-i pi Y/4)
U = [I2, U1]
sig = [Z, X]


def instrument(O, nu, D):
    """Two-outcome instrument from the Gaussian pointer, in the eigenbasis of O (eigenvalues +-1)."""
    w, V = np.linalg.eigh(O)
    # order eigenvalues: +1 first
    idx = np.argsort(-w)
    V = V[:, idx]
    Pp = 0.5 * (1 + nu)
    ops = {}
    for y in (+1, -1):
        p_plus = Pp if y == +1 else 1 - Pp
        p_minus = 1 - Pp if y == +1 else Pp
        def op(rho, p_plus=p_plus, p_minus=p_minus):
            r = V.conj().T @ rho @ V
            r2 = np.array([[p_plus * r[0, 0], 0.5 * D * r[0, 1]], [0.5 * D * r[1, 0], p_minus * r[1, 1]]])
            return V @ r2 @ V.conj().T
        ops[y] = op
    return ops


def env_step(rho, d):
    rho = np.diag(np.diag(rho))  # full Z-dephasing by the world's environment
    return (1 - d) * rho + d * X @ rho @ X


def make_policy(T, seed):
    r = np.random.default_rng(seed)
    table = {}
    def prob1(hist):
        key = tuple(hist)
        if key not in table:
            table[key] = r.uniform(0.05, 0.95)
        return table[key]
    return prob1


def record_law(theta, policy, T, nu, D, d, act=None):
    """theta=(S, pi, sigma); pi maps command k->physical rotation a. act=(h,s) feedback: flip if reading -1."""
    S, piw, sg = theta
    law = {}
    def rec(rho, hist, prob):
        t = len(hist) // 2
        if t == T:
            law[tuple(hist)] = law.get(tuple(hist), 0.0) + prob * np.real(np.trace(rho))
            return
        p1 = policy(hist)
        for k, pk in ((0, 1 - p1), (1, p1)):
            a = piw[k]
            O = U[a].conj().T @ sig[S] @ U[a]
            ops = instrument(O, nu, D)
            for yraw in (+1, -1):
                r2 = ops[yraw](rho)
                yrec = sg * yraw
                if act is not None and yrec == -1:
                    h, s = act
                    r2 = (1 - h * s) * r2 + h * s * X @ r2 @ X
                r2 = env_step(r2, d)
                rec(r2, hist + [k, yrec], prob * pk)
    rec(np.eye(2, dtype=complex) / 2, [], 1.0)
    return law


def classical_law(theta, policy, T, nu, D, d, act=None):
    S, piw, sg = theta
    law = {}
    def rec(pw, hist, prob):  # pw = P(W=+1) of classical world bit
        t = len(hist) // 2
        if t == T:
            law[tuple(hist)] = law.get(tuple(hist), 0.0) + prob
            return
        p1 = policy(hist)
        for k, pk in ((0, 1 - p1), (1, p1)):
            matched = (piw[k] == S)
            for yrec in (+1, -1):
                if matched:
                    # yraw = W*N, P(N=+1)=(1+nu)/2 ; yrec = sg*yraw
                    pyw = {w: 0.5 * (1 + nu * yrec * sg * w) for w in (+1, -1)}
                    py = pw * pyw[+1] + (1 - pw) * pyw[-1]
                    if py == 0:
                        continue
                    pw_post = pw * pyw[+1] / py
                else:
                    py = 0.5
                    e = 0.5 * (1 - D)
                    pw_post = (1 - e) * pw + e * (1 - pw)
                if act is not None and yrec == -1:
                    h, s = act
                    pw_post = (1 - h * s) * pw_post + h * s * (1 - pw_post)
                pw_next = (1 - d) * pw_post + d * (1 - pw_post)
                rec(pw_next, hist + [k, yrec], prob * pk * py)
    rec(0.5, [], 1.0)
    return law


def tv(l1, l2):
    keys = set(l1) | set(l2)
    return 0.5 * sum(abs(l1.get(k, 0) - l2.get(k, 0)) for k in keys)


g = 1.2
nu = erf(g / sqrt(2))
D = exp(-g * g / 2)
d = 0.05
T = 5
res = dict(sign_gauge=0.0, dispatch_gauge=0.0, classical=0.0, nongauge_min=1.0, sign_gauge_act=0.0, classical_act=0.0)
for pol_seed in range(10):
    pol = make_policy(T, 1000 + pol_seed)
    for S in (0, 1):
        for piw in ((0, 1), (1, 0)):
            for sg in (+1, -1):
                L = record_law((S, piw, sg), pol, T, nu, D, d)
                res['sign_gauge'] = max(res['sign_gauge'], tv(L, record_law((S, piw, -sg), pol, T, nu, D, d)))
                sw = (1 - piw[0], 1 - piw[1])
                res['dispatch_gauge'] = max(res['dispatch_gauge'], tv(L, record_law((1 - S, sw, sg), pol, T, nu, D, d)))
                res['classical'] = max(res['classical'], tv(L, classical_law((S, piw, sg), pol, T, nu, D, d)))
                res['nongauge_min'] = min(res['nongauge_min'], tv(L, record_law((1 - S, piw, sg), pol, T, nu, D, d)))
                La = record_law((S, piw, sg), pol, T, nu, D, d, act=(0.5, 0.9))
                res['sign_gauge_act'] = max(res['sign_gauge_act'], tv(La, record_law((S, piw, -sg), pol, T, nu, D, d, act=(0.5, 0.9))))
                res['classical_act'] = max(res['classical_act'], tv(La, classical_law((S, piw, sg), pol, T, nu, D, d, act=(0.5, 0.9))))
out['c_record_laws'] = dict(g=g, nu=nu, D=D, d=d, T=T, n_policies=10, **res)

# ---------------- (d) moments ----------------
# command kappa repeated: E[Y_{t+1}Y_t] = c nu^2 ; lag 2: c^2 nu^2 ; other command: 0
c = 1 - 2 * d
def corr_fixed_command(S, k, lag, act=None):
    piw = (0, 1)
    pol = lambda hist: float(k)  # always command k
    law = classical_law((S, piw, +1), pol, lag + 1, nu, D, d, act)
    return sum(p * h[1] * h[-1] for h, p in law.items())
out['d_moments'] = dict(lag1_matched=corr_fixed_command(0, 0, 1), lag2_matched=corr_fixed_command(0, 0, 2),
                        predicted_lag1=c * nu ** 2, predicted_lag2=c ** 2 * nu ** 2,
                        lag1_mismatched=corr_fixed_command(1, 0, 1))

json.dump(out, open('W1_pointer_gauge.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
