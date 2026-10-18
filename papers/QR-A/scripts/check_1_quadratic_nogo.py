#!/usr/bin/env python3
"""Check 1: quadratic (one-particle) couplings cannot merge two cones.

(a) Exact bound: for A = [[A1, V],[V^*, A2]] with A1^2 = c1^2 1_{s1}, A2^2 = c2^2 1_{s2},
    min_lambda ||A^2 - lambda 1||_HS^2 >= (min(s1,s2)/2) (c1^2 - c2^2)^2   for every V.
    Tested on random and on numerically optimised V (the optimiser tries to make A single-shell).
(b) Interlacing: extreme characteristic speeds move outward under any inter-species mixing.
(c) Schur-Horn: for chiral (1D, s_i = 1) species the velocity matrix eigenvalues majorise the
    bare speeds, so the speed variance cannot decrease.
(d) Two-species Luttinger liquid with density-density coupling: eigen-speeds repel; equal bare
    speeds split (spin-charge-type separation).
(e) Lattice: two 1D walks with different characteristic speeds (2 and 2cos(phi) per step, same
    neighbourhood {-2,0,2}) coupled by an on-site coin or by a hopping term. The principal symbol
    (characteristic speeds) of the coupled walk is computed from the lattice step; the support
    speed is the same for all couplings.
Deterministic (fixed seeds). Output: check_1_output.txt
"""
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import expm, logm

rng = np.random.default_rng(20261007)
out = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.append(s)

sx = np.array([[0, 1], [1, 0]], complex)
sy = np.array([[0, -1j], [1j, 0]], complex)
sz = np.array([[1, 0], [0, -1]], complex)
I2 = np.eye(2)

def rand_unitary(n):
    z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))

def weyl_block(c, u):
    """c * sigma.u conjugated by a random unitary: a single-shell qubit block."""
    U = rand_unitary(2)
    return c * U @ (u[0] * sx + u[1] * sy + u[2] * sz) @ U.conj().T

def dirac_block(c, u):
    al = [np.kron(sx, s) for s in (sx, sy, sz)]
    U = rand_unitary(4)
    return c * U @ sum(ui * a for ui, a in zip(u, al)) @ U.conj().T

def residual(A):
    s = A.shape[0]
    A2 = A @ A
    lam = np.trace(A2).real / s
    return np.linalg.norm(A2 - lam * np.eye(s)) ** 2

say("== (a) single-shell distance bound under arbitrary mixing ==")
worst = np.inf
for trial in range(400):
    u = rng.normal(size=3); u /= np.linalg.norm(u)
    c1, c2 = rng.uniform(0.2, 2.0, size=2)
    kind = trial % 3
    if kind == 0:
        A1, A2 = weyl_block(c1, u), weyl_block(c2, u)
    elif kind == 1:
        A1, A2 = weyl_block(c1, u), dirac_block(c2, u)
    else:
        A1, A2 = dirac_block(c1, u), dirac_block(c2, u)
    s1, s2 = A1.shape[0], A2.shape[0]
    scale = 10 ** rng.uniform(-2, 2)
    V = scale * (rng.normal(size=(s1, s2)) + 1j * rng.normal(size=(s1, s2)))
    A = np.block([[A1, V], [V.conj().T, A2]])
    bound = min(s1, s2) / 2 * (c1 ** 2 - c2 ** 2) ** 2
    worst = min(worst, residual(A) / bound)
say(f"random V (400 trials, |V| from 1e-2 to 1e2): min residual/bound = {worst:.4f} (must be >= 1)")

# optimiser: try to find V making A single-shell
worst_opt = np.inf
for trial in range(30):
    u = np.array([0, 0, 1.0])
    c1, c2 = 1.0, rng.uniform(0.3, 0.9)
    pair = trial % 3
    A1 = weyl_block(c1, u) if pair < 2 else dirac_block(c1, u)
    A2 = weyl_block(c2, u) if pair == 0 else dirac_block(c2, u)
    s1, s2 = A1.shape[0], A2.shape[0]
    def f(x):
        V = (x[:s1 * s2] + 1j * x[s1 * s2:]).reshape(s1, s2)
        return residual(np.block([[A1, V], [V.conj().T, A2]]))
    best = np.inf
    for start in range(4):
        x0 = rng.normal(size=2 * s1 * s2) * 10 ** rng.uniform(-1, 1)
        r = minimize(f, x0, method="BFGS", options={"gtol": 1e-12, "maxiter": 4000})
        best = min(best, r.fun)
    bound = min(s1, s2) / 2 * (c1 ** 2 - c2 ** 2) ** 2
    worst_opt = min(worst_opt, best / bound)
say(f"optimised V (30 problems x 4 starts): min residual/bound = {worst_opt:.6f} (>= 1; ~1 means bound is attained)")

say("\n== (b) interlacing: extreme characteristic speeds move outward ==")
viol = 0
for trial in range(2000):
    u = rng.normal(size=3); u /= np.linalg.norm(u)
    c1, c2 = rng.uniform(0.2, 2.0, size=2)
    A1, A2 = weyl_block(c1, u), dirac_block(c2, u)
    V = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))
    V *= 10 ** rng.uniform(-3, 1)
    ev = np.linalg.eigvalsh(np.block([[A1, V], [V.conj().T, A2]]))
    if ev.max() < max(c1, c2) - 1e-12 or ev.min() > -max(c1, c2) + 1e-12:
        viol += 1
say(f"2000 trials: violations of lambda_max >= max(c1,c2), lambda_min <= -max(c1,c2): {viol}")

say("\n== (c) chiral species: eigen-speeds majorise bare speeds (variance never decreases) ==")
viol = 0; minratio = np.inf
for trial in range(2000):
    n = rng.integers(2, 7)
    c = rng.uniform(0.1, 1.0, size=n)
    G = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); G = (G + G.conj().T) / 2
    np.fill_diagonal(G, 0)
    M = np.diag(c) + 10 ** rng.uniform(-3, 0) * G
    lam = np.linalg.eigvalsh(M)
    if lam.var() < c.var() - 1e-14:
        viol += 1
    if c.var() > 0:
        minratio = min(minratio, lam.var() / c.var())
say(f"2000 trials: variance decreases: {viol}; min var(eig)/var(bare) = {minratio:.6f}")
c1, c2 = 1.0, 0.8
for g in [0, 0.05, 0.1, 0.3]:
    lam = np.linalg.eigvalsh(np.array([[c1, g], [g, c2]]))
    say(f"  chiral pair c=(1,0.8), mixing g={g}: speeds {lam[1]:.6f}, {lam[0]:.6f}, spread {lam[1]-lam[0]:.6f}")

say("\n== (d) two-species Luttinger liquid, density-density coupling ==")
def lutt_speeds(v1, v2, g):
    U = np.array([[v1, g], [g, v2]]); V = np.diag([v1, v2])
    w2 = np.sort(np.linalg.eigvals(U @ V).real)
    return np.sqrt(w2)
for (v1, v2) in [(1.0, 1.0), (1.0, 0.8)]:
    for g in [0, 0.05, 0.2, 0.5]:
        w = lutt_speeds(v1, v2, g)
        say(f"  v=({v1},{v2}) g={g}: eigen-speeds {w[1]:.6f} {w[0]:.6f} spread {w[1]-w[0]:.6f}")
viol = 0
for trial in range(5000):
    v1, v2 = rng.uniform(0.2, 2, size=2)
    g = rng.uniform(-0.99, 0.99) * np.sqrt(v1 * v2)
    w = lutt_speeds(v1, v2, g)
    if w[1] < max(v1, v2) - 1e-12 or w[0] > min(v1, v2) + 1e-12:
        viol += 1
say(f"  5000 random stable couplings: violations of repulsion: {viol}")

say("\n== (e) lattice: two coupled walks, characteristic speeds and support ==")
# neighbourhood {-2,0,2} per step; species A: S(k)^2 (speed 2); species B: S R(phi) S R(-phi) (speed 2cos phi)
def S(k): return np.diag([np.exp(-1j * k), np.exp(1j * k)])
def R(a): return expm(-1j * a * sy)
phi = 0.6
def WA(k): return S(k) @ S(k)
def WB(k): return S(k) @ R(phi) @ S(k) @ R(-phi)
tau = np.kron(sx, I2)  # species-exchange generator
def W_onsite(k, eps):
    return np.block([[WA(k), np.zeros((2, 2))], [np.zeros((2, 2)), WB(k)]]) @ expm(-1j * eps * tau)
def W_hop(k, eps):
    # hopping mixing: species exchange accompanied by a shift, generator eps*(sin k) tau (first order in k)
    Hhop = eps * np.sin(k) * np.kron(sx, sz)
    return np.block([[WA(k), np.zeros((2, 2))], [np.zeros((2, 2)), WB(k)]]) @ expm(-1j * Hhop)

def principal_speeds(Wfun, eps, h=1e-4):
    # effective generator H(k) = i log W(k); principal part = d/dk H at k=0 for massless,
    # but with on-site mixing the k=0 generator is nonzero: principal part is the k-linear term
    # of H(k) - H(0) evaluated by symmetric difference; its eigenvalues are characteristic speeds
    Hp = 1j * logm(Wfun(h, eps)); Hm = 1j * logm(Wfun(-h, eps))
    D = (Hp - Hm) / (2 * h)
    D = (D + D.conj().T) / 2
    return np.sort(np.linalg.eigvalsh(D))

say(f"species A speed 2, species B speed 2cos(phi) = {2*np.cos(phi):.6f}")
for eps in [0.0, 0.02, 0.1, 0.3]:
    sp = principal_speeds(W_onsite, eps)
    say(f"  on-site mixing eps={eps}: speeds of k-linear part of i log W at k=0: {np.round(sp,6)}")
for eps in [0.0, 0.1, 0.3, 0.6]:
    sp = principal_speeds(W_hop, eps)
    say(f"  hopping mixing eps={eps}: speeds {np.round(sp,6)}")

# support speed: Fourier coefficients of W(k) as a function of k
def support(Wfun, eps, n=64):
    ks = 2 * np.pi * np.arange(n) / n
    Ws = np.array([Wfun(k, eps) for k in ks])
    coef = np.fft.fft(Ws, axis=0) / n   # coefficient of e^{-i k h} at h = index
    hs = [h if h < n // 2 else h - n for h in range(n)]
    present = sorted(h for h, c in zip(hs, coef) if np.abs(c).max() > 1e-12)
    return present
say(f"  support (shifts present in W(k)) on-site eps=0.3: {support(W_onsite, 0.3)}")
say(f"  support (shifts present in W(k)) hopping eps=0.3 (generator not finite range, check decay):")
ks = 2 * np.pi * np.arange(64) / 64
coef = np.fft.fft(np.array([W_hop(k, 0.3) for k in ks]), axis=0) / 64
amp = [np.abs(coef[h]).max() for h in range(8)]
say("    max |coefficient| at shifts 0..7: " + " ".join(f"{a:.2e}" for a in amp))

# a finite-range hopping coupling: insert a conditional-shift mixing unitary  M(k) = exp(-i eps (cos k tau_x + sin k tau_y) x 1)
def W_hopfr(k, eps):
    G = np.cos(k) * np.kron(sx, I2) + np.sin(k) * np.kron(sy, I2)
    # G^2 = 1, so exp(-i eps G) = cos eps - i sin eps G : finite range (shifts -1,0,1)
    M = np.cos(eps) * np.eye(4) - 1j * np.sin(eps) * G
    return np.block([[WA(k), np.zeros((2, 2))], [np.zeros((2, 2)), WB(k)]]) @ M
for eps in [0.0, 0.1, 0.3, 0.6]:
    sp = principal_speeds(W_hopfr, eps)
    say(f"  finite-range hopping mixing eps={eps}: speeds {np.round(sp,6)}; support {support(W_hopfr, eps)}")

open(__file__.replace(".py", "_output.txt").replace("check_1_quadratic_nogo_output", "check_1_output"), "w").write("\n".join(out) + "\n")
