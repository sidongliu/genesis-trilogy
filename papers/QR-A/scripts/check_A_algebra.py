"""Check A: algebraic statements used in the QR-A candidate.

A1  Single-shell <=> Euclidean Clifford relations for first-order Hermitian symbols
    H(k) = sum_i k_i alpha_i + mu beta.
A2  gamma^0 = beta, gamma^i = beta alpha_i satisfy {gamma^mu, gamma^nu} = 2 eta^{mu nu}, eta = diag(1,-1,...,-1).
A3  det(omega - H(k)) = (omega^2 - |k|^2 - mu^2)^{s/2} under A1 (Lorentzian characteristic form).
A4  Hermitian symbols always give real roots in omega (hyperbolicity); non-Clifford symbols split the shell.
A5  A quadratic form hyperbolic w.r.t. a direction has signature (1, r) (random test of both directions).
A6  Maximal number of pairwise anticommuting Hermitian involutions on C^s: 3 for s=2, 5 for s=4,
    1 for odd s (numerical minimisation + trace argument).
A7  Pauli determinant form det(x0 + x.sigma) = x0^2 - |x|^2, PSD cone = future cone, SL(2,C) congruence preserves det.
A8  The July QR-A matrices gamma_0 = sz x 1, gamma_j = i sy x s_j equal beta, beta alpha_j for the Dirac alpha, beta.
A9  Sylvester: no real congruence maps a positive form to an indefinite one (inertia check on random congruences).
"""
import numpy as np
from itertools import combinations
from scipy.optimize import minimize

rng = np.random.default_rng(20261005)
I2 = np.eye(2, dtype=complex)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
paulis = [sx, sy, sz]
out = {}


def anti(a, b):
    return a @ b + b @ a


def rand_unitary(n):
    z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))


def rand_orth(n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(np.diag(r))


# Dirac representation on C^4 for d = 3, massive
alpha = [np.kron(sx, p) for p in paulis]
beta = np.kron(sz, I2)

# A1/A3: random unitary conjugation and random rotation of the momentum frame keep Clifford relations
maxdev_shell = 0.0
maxdev_char = 0.0
for trial in range(200):
    V = rand_unitary(4)
    R = rand_orth(3)
    al = [V @ sum(R[i, j] * alpha[j] for j in range(3)) @ V.conj().T for i in range(3)]
    be = V @ beta @ V.conj().T
    k = rng.normal(size=3)
    mu = rng.normal()
    H = sum(k[i] * al[i] for i in range(3)) + mu * be
    maxdev_shell = max(maxdev_shell, np.abs(H @ H - (k @ k + mu ** 2) * np.eye(4)).max())
    w = rng.normal() * 3
    lhs = np.linalg.det(w * np.eye(4) - H)
    rhs = (w ** 2 - k @ k - mu ** 2) ** 2
    maxdev_char = max(maxdev_char, abs(lhs - rhs) / (1 + abs(rhs)))
out["A1_shell_dev_clifford"] = maxdev_shell
out["A3_charpoly_dev"] = maxdev_char

# A1 converse direction: if all eigenvalues of H(k) lie on +-sqrt(Q(k)+mu^2) for all k, then
# H(k)^2 = (Q+mu^2) 1 (Hermitian, diagonalisable); polarisation gives the relations.
# Numerical illustration: a generic Hermitian (non-Clifford) symbol has split shells.
splits = []
for trial in range(200):
    A = [(lambda M: (M + M.conj().T) / 2)(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(3)]
    k = rng.normal(size=3)
    H = sum(k[i] * A[i] for i in range(3))
    ev = np.linalg.eigvalsh(H)
    splits.append(np.ptp(ev ** 2) / np.mean(ev ** 2))
out["A4_generic_symbol_min_relative_shell_split"] = float(np.min(splits))
# Polarisation identity check: H(k)^2 scalar for all k  <=>  {a_i,a_j} = 2 Q_ij 1
# verify on the Clifford family that Q recovered from tr(H^2)/s is Euclidean positive definite
Q = np.array([[np.trace(anti(alpha[i], alpha[j])).real / 8 for j in range(3)] for i in range(3)])
out["A1_Q_from_HS"] = Q.tolist()

# A2: Lorentzian Clifford generators from Euclidean ones, d = 3
gam = [beta] + [beta @ a for a in alpha]
eta = np.diag([1, -1, -1, -1])
dev = 0.0
for m in range(4):
    for n in range(4):
        dev = max(dev, np.abs(anti(gam[m], gam[n]) - 2 * eta[m, n] * np.eye(4)).max())
out["A2_lorentz_clifford_dev"] = dev
out["A2_gamma0_hermitian"] = bool(np.allclose(gam[0], gam[0].conj().T))
out["A2_gammai_antihermitian"] = bool(all(np.allclose(g, -g.conj().T) for g in gam[1:]))

# A8: July QR-A matrices
july = [np.kron(sz, I2)] + [1j * np.kron(sy, p) for p in paulis]
out["A8_july_equals_beta_alpha"] = bool(all(np.allclose(july[m], gam[m]) for m in range(4)))

# A4: hyperbolicity: roots of det(omega - H(k)) real for any Hermitian symbol (eigenvalues of Hermitian H)
imag_max = 0.0
for trial in range(200):
    A = [(lambda M: (M + M.conj().T) / 2)(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))) for _ in range(2)]
    k = rng.normal(size=2)
    H = k[0] * A[0] + k[1] * A[1]
    coeff = np.poly(H)  # characteristic polynomial coefficients
    imag_max = max(imag_max, np.abs(np.roots(coeff).imag).max())
out["A4_max_imag_root_hermitian_symbol"] = imag_max

# A5: hyperbolic quadratic forms are Lorentzian (1, r) -- random test
agree = 0
tested = 0
for trial in range(4000):
    n = 4
    S = rng.normal(size=(n, n))
    S = (S + S.T) / 2
    e = rng.normal(size=n)
    pe = e @ S @ e
    if abs(pe) < 1e-3:
        continue
    if pe < 0:
        S = -S
        pe = -pe
    # hyperbolic w.r.t. e: p(xi + t e) has real roots for all xi  <=>  discriminant >= 0 for all xi
    # <=>  M = (S e)(S e)^T - p(e) S is positive semidefinite (exact criterion)
    Se = S @ e
    M = np.outer(Se, Se) - pe * S
    hyper = np.linalg.eigvalsh(M).min() >= -1e-10
    evs = np.linalg.eigvalsh(S)
    npos = int((evs > 1e-12).sum())
    lorentz = (npos == 1)
    tested += 1
    agree += int(hyper == lorentz)
out["A5_hyperbolic_iff_one_positive_eig_agreement"] = f"{agree}/{tested}"

# A6: anticommuting Hermitian involutions
def herm_from(v, s):
    M = np.zeros((s, s), dtype=complex)
    iu = np.triu_indices(s, 1)
    M[np.diag_indices(s)] = v[:s]
    nre = len(iu[0])
    M[iu] = v[s:s + nre] + 1j * v[s + nre:s + 2 * nre]
    M = M + np.triu(M, 1).conj().T
    return M


def anticomm_loss(v, s, m):
    npar = s * s
    Ms = [herm_from(v[i * npar:(i + 1) * npar], s) for i in range(m)]
    L = 0.0
    for M in Ms:
        L += np.linalg.norm(M @ M - np.eye(s)) ** 2
    for a, b in combinations(Ms, 2):
        L += np.linalg.norm(anti(a, b)) ** 2
    return L


def best_loss(s, m, starts=40):
    best = np.inf
    for _ in range(starts):
        v0 = rng.normal(size=m * s * s)
        res = minimize(anticomm_loss, v0, args=(s, m), method="BFGS", options={"maxiter": 4000, "gtol": 1e-12})
        best = min(best, res.fun)
    return best


out["A6_s2_m3_minloss"] = best_loss(2, 3)
out["A6_s2_m4_minloss"] = best_loss(2, 4)
out["A6_s3_m2_minloss"] = best_loss(3, 2)
out["A6_s4_m5_minloss"] = best_loss(4, 5, starts=20)
out["A6_s4_m6_minloss"] = best_loss(4, 6, starts=20)

# A7: Pauli determinant form
dev7 = 0.0
cone_ok = True
for trial in range(300):
    x = rng.normal(size=4)
    X = x[0] * I2 + sum(x[i + 1] * paulis[i] for i in range(3))
    dev7 = max(dev7, abs(np.linalg.det(X).real - (x[0] ** 2 - x[1:] @ x[1:])))
    psd = np.linalg.eigvalsh(X).min() >= -1e-12
    future = (x[0] >= np.linalg.norm(x[1:]) - 1e-12)
    cone_ok &= (psd == future)
    S = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    S = S / np.sqrt(np.linalg.det(S))  # det S = 1
    Y = S @ X @ S.conj().T
    dev7 = max(dev7, abs(np.linalg.det(Y) - np.linalg.det(X)))
out["A7_det_form_dev"] = dev7
out["A7_psd_cone_equals_future_cone"] = bool(cone_ok)

# A9: Sylvester inertia: congruence by random invertible matrices keeps the number of negative eigenvalues
inertia_ok = True
for trial in range(200):
    n = 4
    G = rng.normal(size=(n, n))
    G = G @ G.T + 0.1 * np.eye(n)  # positive definite control form
    T = rng.normal(size=(n, n))
    neg = (np.linalg.eigvalsh(T.T @ G @ T) < 0).sum()
    inertia_ok &= (neg == 0)
out["A9_congruence_of_positive_form_never_indefinite"] = bool(inertia_ok)

for k, v in out.items():
    print(f"{k}: {v}")
