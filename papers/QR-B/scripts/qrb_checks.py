"""Checks for the QR-B candidate (agent A, 2026-10-04).

Own implementation; nothing imported from other research folders.
Sections follow the candidate manuscript:
  A  channel of U = exp[-i lam X (b+b^dag)] for coherent and general inputs
  B  output field marginal, stress cross term and its counterexamples
  C  switch: Parseval identity W = lam^2 * omega_bar, F_g = (g')^2/4, Gram matrix K
  D  energy-accuracy theorem: analytic bound, exact optimum (ground states),
     Gaussian family, coherent family, random-state test of the two inequalities
  E  persistence task with finite-energy gate: recursion, contraction, Lyapunov,
     loss, coupling rate, finite window, compensated randomization, active law,
     finite precision, record-drive condition, energy consequences
  F  reuse of one drive mode by two encounters: marginal unchanged, errors correlated
Run: python3 qrb_checks.py   (writes qrb_checks_output.json beside the script)
"""
from pathlib import Path
from fractions import Fraction
import json
import math

import numpy as np
from scipy.linalg import expm, eigh_tridiagonal
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

OUT = Path(__file__).with_name("qrb_checks_output.json")
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1.0, -1.0]).astype(complex)
I2 = np.eye(2, dtype=complex)
C_BATH, NU, H_GATE = 0.9, 0.8, 0.4


def ops(dim):
    b = np.diag(np.sqrt(np.arange(1, dim)), 1).astype(complex)
    return b, b.conj().T


def coherent(alpha, dim):
    v = np.zeros(dim, complex)
    v[0] = np.exp(-abs(alpha) ** 2 / 2)
    for k in range(1, dim):
        v[k] = v[k - 1] * alpha / np.sqrt(k)
    return v


def squeezed_vacuum(r, dim):
    """|0,r> with Q-variance e^{-2r} (Q=b+b^dag has vacuum variance 1)."""
    b, bd = ops(dim)
    S = expm(0.5 * r * (b @ b - bd @ bd))
    v = np.zeros(dim, complex)
    v[0] = 1
    return S @ v


def displace(alpha, dim):
    b, bd = ops(dim)
    return expm(alpha * bd - np.conj(alpha) * b)


# ----------------------------------------------------------------- A channel
def check_channel():
    rows = []
    cases = [(1.0, None), (4.0, None), (16.0, None), (None, (1.3, 0.4))]
    xs = {1: np.array([1, 1]) / np.sqrt(2), -1: np.array([1, -1]) / np.sqrt(2)}
    for N, generic in cases:
        if generic is None:
            lam = np.pi / (4 * np.sqrt(N))
            alpha = np.sqrt(N)
        else:
            alpha, lam = generic
        dim = int(alpha ** 2 + 14 * np.sqrt(alpha ** 2 + 1) + 60)
        b, bd = ops(dim)
        U = expm(-1j * lam * np.kron(X, b + bd))
        ket = coherent(alpha, dim)
        err_coef = 0.0
        # matrix units in the X eigenbasis
        for x in (1, -1):
            for xp in (1, -1):
                rho = np.outer(xs[x], xs[xp].conj())
                out = U @ np.kron(rho, np.outer(ket, ket.conj())) @ U.conj().T
                spin = np.einsum("aibi->ab", out.reshape(2, dim, 2, dim))
                coef = xs[x].conj() @ spin @ xs[xp]
                pred = np.exp(-lam ** 2 * (1 - x * xp) - 2j * alpha * lam * (x - xp))
                err_coef = max(err_coef, abs(coef - pred))
        row = dict(alpha=alpha, lam=lam, dim=dim, coefficient_max_error=float(err_coef))
        if generic is None:
            s = (1 + np.exp(-2 * lam ** 2)) / 2
            err_ch = 0.0
            for axis in (X, Y, Z):
                for sg in (1, -1):
                    rho = (I2 + sg * axis) / 2
                    out = U @ np.kron(rho, np.outer(ket, ket.conj())) @ U.conj().T
                    spin = np.einsum("aibi->ab", out.reshape(2, dim, 2, dim))
                    err_ch = max(err_ch, np.max(abs(spin - (s * X @ rho @ X + (1 - s) * rho))))
            row.update(N=N, s=float(s), eps=float(1 - s), channel_max_error=float(err_ch),
                       eps_closed=float((1 - np.exp(-np.pi ** 2 / (8 * N))) / 2))
            assert err_ch < 1e-10
        assert err_coef < 1e-10
        rows.append(row)
    return rows


# --------------------------------------------- B field marginal and cross term
def check_field_and_cross():
    N = 16.0
    lam = np.pi / (4 * np.sqrt(N))
    alpha = np.sqrt(N)
    dim = 90
    b, bd = ops(dim)
    U = expm(-1j * lam * np.kron(X, b + bd))
    ket = coherent(alpha, dim)
    worst = 0.0
    for z in (-1.0, 0.3, 1.0):
        rho_w = (I2 + z * Z) / 2
        out = U @ np.kron(rho_w, np.outer(ket, ket.conj())) @ U.conj().T
        field = np.einsum("aiaj->ij", out.reshape(2, dim, 2, dim))
        vp, vm = coherent(alpha - 1j * lam, dim), coherent(alpha + 1j * lam, dim)
        pred = 0.5 * (np.outer(vp, vp.conj()) + np.outer(vm, vm.conj()))
        worst = max(worst, np.max(abs(field - pred)))
    assert worst < 1e-10
    # Heisenberg identity  U^dag b U = b - i lam X, so
    # U^dag b^dag b U = b^dag b - lam X P + lam^2 with P = i(b^dag - b)
    P = 1j * (bd - b)
    lhs = U.conj().T @ np.kron(I2, bd @ b) @ U
    rhs = np.kron(I2, bd @ b) - lam * np.kron(X, P) + lam ** 2 * np.eye(2 * dim)
    k = 40  # compare on low Fock block, away from truncation edge
    mask = np.zeros(2 * dim, bool)
    for s in range(2):
        mask[s * dim:s * dim + k] = True
    ident_err = float(np.max(abs((lhs - rhs)[np.ix_(mask, mask)])))
    assert ident_err < 1e-9

    # counterexamples: Z-diagonal world marginal, nonzero cross terms
    up = np.array([1, 0], complex); dn = np.array([0, 1], complex)
    f0 = np.zeros(dim, complex); f0[0] = 1
    f1 = np.zeros(dim, complex); f1[1] = 1
    psi1 = (np.kron(up, f0) + np.kron(dn, f1)) / np.sqrt(2)
    psi2 = (np.kron(up, f0) + 1j * np.kron(dn, f1)) / np.sqrt(2)

    def marg(psi):
        r = np.outer(psi, psi.conj()).reshape(2, dim, 2, dim)
        return np.einsum("aibi->ab", r)

    out = {}
    for name, psi in (("plus", psi1), ("i", psi2)):
        out[name] = dict(
            world_marginal=[[complex(v).real for v in row] for row in marg(psi)],
            X_b=complex(psi.conj() @ np.kron(X, b) @ psi),
            X_Q=float((psi.conj() @ np.kron(X, b + bd) @ psi).real),
            X_P=float((psi.conj() @ np.kron(X, P) @ psi).real),
            delta_n=float((psi.conj() @ (lhs - np.kron(I2, bd @ b)) @ psi).real),
        )
        out[name]["X_b"] = [out[name]["X_b"].real, out[name]["X_b"].imag]
    # classically correlated (block diagonal in world Z basis) joint state: zero
    rho_cc = 0.5 * np.kron(np.outer(up, up), np.outer(coherent(1.0, dim), coherent(1.0, dim).conj())) \
        + 0.5 * np.kron(np.outer(dn, dn), np.outer(coherent(2.0, dim), coherent(2.0, dim).conj()))
    cc = float(abs(np.trace(rho_cc @ np.kron(X, b + bd))) + abs(np.trace(rho_cc @ np.kron(X, P))))
    assert cc < 1e-12
    assert abs(out["plus"]["X_Q"] - 1) < 1e-12 and abs(out["i"]["X_P"] - 1) < 1e-12
    return dict(field_marginal_max_error=float(worst), heisenberg_identity_error=ident_err,
                counterexamples=out, classically_correlated_cross_terms=cc)


# --------------------------------------------------------------- C the switch
def bump(u, c, w):
    t = (u - c) / w
    return np.where(abs(t) < 1, np.exp(1 - 1 / np.clip(1 - t * t, 1e-300, None)), 0.0)


def dbump(u, c, w):
    t = (u - c) / w
    inside = abs(t) < 1
    val = np.zeros_like(u, dtype=float)
    tt = t[inside]
    val[inside] = np.exp(1 - 1 / (1 - tt * tt)) * (-2 * tt / (1 - tt * tt) ** 2) / w
    return val


def check_switch():
    c, w, amp = 0.0, 1.5, 0.7
    us = np.linspace(-w, w, 8001)
    g = amp * bump(us, c, w)
    gp = amp * dbump(us, c, w)
    du = us[1] - us[0]
    W = float(np.trapezoid(gp ** 2, us) / 4)

    def ghat(om):
        return np.trapezoid(g * np.exp(-1j * om * us), us)

    oms = np.linspace(0.0, 220, 44001)
    gh = np.array([ghat(o) for o in oms])
    lam2 = float(np.trapezoid(oms * abs(gh) ** 2, oms) / (4 * np.pi))
    work_parseval = float(np.trapezoid(oms ** 2 * abs(gh) ** 2, oms) / (4 * np.pi))
    omega_bar = work_parseval / lam2
    # pointwise: 4 lam^2 (Im psi)^2 = (g')^2/4 with psi = (1/lam) int (om/4pi) conj(ghat) e^{-i om u}
    pts = [-1.0, -0.4, 0.2, 0.9]
    pw = []
    for u0 in pts:
        psi = np.trapezoid(oms / (4 * np.pi) * np.conj(gh) * np.exp(-1j * oms * u0), oms) / np.sqrt(lam2)
        lhs = 4 * lam2 * psi.imag ** 2
        rhs = (amp * dbump(np.array([u0]), c, w)[0]) ** 2 / 4
        pw.append(dict(u=u0, four_lam2_Impsi2=float(lhs), gprime2_over4=float(rhs)))
        assert abs(lhs - rhs) < 2e-7
    assert abs(W - work_parseval) < 1e-7
    # Gram matrix of derivatives (K) for four bumps
    centres = [(0.0, 1.0), (0.5, 1.0), (0.3, 2.0), (-2.0, 0.7)]
    uu = np.linspace(-4, 4, 40001)
    duu = uu[1] - uu[0]
    D = np.array([dbump(uu, cc, ww) for cc, ww in centres])
    K = D @ D.T * duu / 4
    ev = np.linalg.eigvalsh(K)
    assert ev.min() > 0
    return dict(W_direct=W, W_parseval=work_parseval, lambda_squared=lam2, omega_bar=omega_bar,
                pointwise=pw, K_eigenvalues=ev.tolist())


# --------------------------------------------- D energy-accuracy theorem
def ell(eps):
    return -0.5 * math.log(1 - 2 * eps)


def n_coherent(eps):
    return math.pi ** 2 / (16 * ell(eps))


def n_gauss(eps):
    return (math.sqrt(1 + math.pi ** 2 / (4 * ell(eps))) - 1) / 2


def n_gauss_work(eps):
    l = ell(eps)
    return 0.5 * math.sqrt((1 + math.pi ** 2 / (4 * l)) * (1 + 4 * l)) - 0.5


def bound0(eps):
    th = math.acos(2 * eps - 1)
    return th * (1 - 2 * eps) / (4 * math.sqrt(eps * (1 - eps))) - 0.5


def bound1(eps):
    th = math.acos(2 * eps - 1)
    return th / (4 * math.sqrt(eps * (1 - eps))) - 0.5


class Grid:
    def __init__(self, L=14.0, n=5600):
        self.x = np.linspace(-L, L, n)
        self.h = self.x[1] - self.x[0]
        self.off = -0.5 / self.h ** 2 * np.ones(n - 1)
        self.kin = 1.0 / self.h ** 2

    def ground(self, mu, lam):
        diag = self.kin + 0.5 * self.x ** 2 + mu * np.cos(2 * np.sqrt(2) * lam * self.x)
        w, v = eigh_tridiagonal(diag, self.off, select="i", select_range=(0, 0))
        psi = v[:, 0]
        psi = psi / np.sqrt(np.sum(psi ** 2))
        return psi

    def stats(self, psi, lam):
        cosv = float(np.sum(psi ** 2 * np.cos(2 * np.sqrt(2) * lam * self.x)))
        x2 = float(np.sum(psi ** 2 * self.x ** 2))
        dpsi = np.diff(psi) / self.h
        p2 = float(np.sum(dpsi ** 2))  # <p^2> with hbar=1, discrete
        n = 0.5 * (x2 + p2) - 0.5
        return cosv, n


def exact_optimum(eps, grid, with_work=False):
    target = 2 * eps - 1

    def n_at(lam):
        def f(mu):
            return grid.stats(grid.ground(mu, lam), lam)[0] - target
        lo, hi = 0.0, 1.0
        if f(lo) < 0:
            return np.inf
        while f(hi) > 0:
            hi *= 2
            if hi > 1e7:
                return np.inf
        mu = brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200)
        n = grid.stats(grid.ground(mu, lam), lam)[1]
        return n + (lam ** 2 if with_work else 0.0)

    # bracket lambda near the Gaussian optimum
    l = ell(eps)
    a = math.pi ** 2 / (16 * l)
    V = (math.sqrt((1 + 4 * l) / (1 + 4 * a)) if with_work else 1 / math.sqrt(1 + 4 * a))
    lam0 = math.sqrt(l / V)
    res = minimize_scalar(n_at, bounds=(0.4 * lam0, 2.0 * lam0), method="bounded",
                          options={"xatol": 1e-6})
    return float(res.fun), float(res.x)


def gaussian_fock_check():
    """Fock-space check of visibility e^{-2 lam^2 V} and N = alpha^2 + (V+1/V-2)/4."""
    dim = 160
    b, bd = ops(dim)
    r = 0.6
    V = math.exp(-2 * r)
    lam = 0.35
    alpha = math.pi / (4 * lam)
    state = displace(alpha, dim) @ squeezed_vacuum(r, dim)
    chi = state.conj() @ expm(-2j * lam * (b + bd)) @ state
    n = (state.conj() @ bd @ b @ state).real
    pred_chi = -math.exp(-2 * lam ** 2 * V)
    pred_n = alpha ** 2 + (V + 1 / V - 2) / 4
    assert abs(chi - pred_chi) < 1e-8 and abs(n - pred_n) < 1e-8
    return dict(r=r, V=V, lam=lam, chi=[chi.real, chi.imag], pred_chi=pred_chi, n=n, pred_n=pred_n)


def random_state_inequalities(trials=400, seed=11):
    rng = np.random.default_rng(seed)
    dim = 60
    b, bd = ops(dim)
    Q = b + bd
    P = 1j * (bd - b)
    evals, evecs = np.linalg.eigh(Q)
    worst_margin = np.inf
    tested = 0
    for _ in range(trials):
        kmax = rng.integers(2, 40)
        v = np.zeros(dim, complex)
        v[:kmax] = rng.normal(size=kmax) + 1j * rng.normal(size=kmax)
        v /= np.linalg.norm(v)
        lam = rng.uniform(0.05, 1.5)
        U = evecs @ np.diag(np.exp(-2j * lam * evals)) @ evecs.conj().T
        chi = v.conj() @ U @ v
        eps = (1 + chi.real) / 2
        if not (1e-6 < eps < 0.5):
            continue
        n = (v.conj() @ bd @ b @ v).real
        # the two ingredient inequalities
        q2 = (v.conj() @ Q @ Q @ v).real
        th = math.acos(2 * eps - 1)
        assert q2 >= th ** 2 / (4 * lam ** 2) - 1e-9
        dP2 = (v.conj() @ P @ P @ v).real - (v.conj() @ P @ v).real ** 2
        assert dP2 >= (2 * lam * abs(chi)) ** 2 / (1 - abs(chi) ** 2) - 1e-9
        margin = n - bound0(eps)
        worst_margin = min(worst_margin, margin)
        tested += 1
        assert margin >= -1e-9
    return dict(tested=tested, smallest_margin_N_minus_bound=float(worst_margin))


def check_energy_theorem():
    grid = Grid()
    rows = []
    for eps in (0.1, 0.05, 0.02, 0.01, 0.005, 0.001):
        nopt, lamopt = exact_optimum(eps, grid)
        nwopt, lamwopt = exact_optimum(eps, grid, with_work=True)
        row = dict(eps=eps, coherent_N=n_coherent(eps), coherent_N_plus_work=n_coherent(eps) + math.pi ** 2 / (16 * n_coherent(eps)),
                   gaussian_N=n_gauss(eps), gaussian_N_plus_work=n_gauss_work(eps),
                   exact_N=nopt, exact_lambda=lamopt, exact_N_plus_work=nwopt, exact_lambda_work=lamwopt,
                   bound_N=bound0(eps), bound_N_plus_work=bound1(eps),
                   asymptotic_pi_over_4_sqrt_eps=math.pi / (4 * math.sqrt(eps)))
        assert row["bound_N"] <= row["exact_N"] + 1e-6 <= row["gaussian_N"] + 2e-6
        assert row["bound_N_plus_work"] <= row["exact_N_plus_work"] + 1e-6 <= row["gaussian_N_plus_work"] + 2e-6
        rows.append(row)
    # the coherent plus one activation work at failure .01 (for the record)
    return dict(table=rows, gaussian_fock=gaussian_fock_check(), random_states=random_state_inequalities())


def classical_bound(eps):
    return (math.pi - math.acos(1 - 2 * eps)) ** 2 / (16 * ell(eps))


def coherent_optimum(eps):
    """Best single coherent drive at failure eps, allowing under-rotation:
    Re chi = e^{-2t} cos(4 lam Re a) with t = lam^2 <= ell."""
    l = ell(eps)

    def cost(t):
        c = (1 - 2 * eps) * math.exp(2 * t)
        return (math.pi - math.acos(min(1.0, c))) ** 2 / (16 * t)
    res = minimize_scalar(cost, bounds=(1e-6 * l, l), method="bounded", options={"xatol": 1e-14})
    return float(min(res.fun, cost(l)))


def classical_mixture_test(trials=3000, seed=5):
    """Random finite mixtures of coherent states: N >= classical bound at their own eps."""
    rng = np.random.default_rng(seed)
    worst = np.inf
    tested = 0
    for _ in range(trials):
        k = rng.integers(1, 6)
        w = rng.dirichlet(np.ones(k))
        lam = rng.uniform(0.05, 1.2)
        beta = rng.normal(np.pi / (4 * lam), 0.6, size=k) + 1j * rng.normal(0, 1.0, size=k)
        chi = np.sum(w * np.exp(-2 * lam ** 2) * np.exp(-4j * lam * beta.real))
        eps = (1 + chi.real) / 2
        if not (1e-7 < eps < 0.5):
            continue
        n = float(np.sum(w * abs(beta) ** 2))
        margin = n - classical_bound(eps)
        worst = min(worst, margin)
        tested += 1
        assert margin >= -1e-9
    return dict(tested=tested, smallest_margin=float(worst))


def check_classical():
    rows = []
    for eps in (0.1, 0.05, 0.01, 0.001, 1e-4):
        rows.append(dict(eps=eps, classical_bound=classical_bound(eps), coherent_half_turn=n_coherent(eps),
                         coherent_optimum=coherent_optimum(eps), ratio_to_pi2_16eps=classical_bound(eps) * 16 * eps / math.pi ** 2,
                         gaussian=n_gauss(eps), universal_bound=bound0(eps)))
        assert rows[-1]["classical_bound"] <= rows[-1]["coherent_optimum"] + 1e-9 <= rows[-1]["coherent_half_turn"] + 2e-9
    return dict(table=rows, random_mixtures=classical_mixture_test())


# --------------------------------------------- E persistence task
def q_fraction(n):
    p = Fraction(197, 250)  # (1 + c nu^2)/2 with c=.9, nu=.8
    return sum(Fraction(math.comb(n, k)) * min(p ** k * (1 - p) ** (n - k), Fraction(1, 2) ** n)
               for k in range(n + 1)) / 2


def gate_s(N):
    return (1 + math.exp(-math.pi ** 2 / (8 * N))) / 2


def enumerate_step(s, matched, m, c=C_BATH, nu=NU, h=H_GATE):
    """Exact one-step enumeration of world sign, reading, gate, flip success, bath."""
    after, attempt = 0.0, 0.0
    for w in (1, -1):
        pw = (1 + w * m) / 2
        for y in (1, -1):
            py = (1 + y * w * (nu if matched else 0.0)) / 2
            for acc, pa in ((True, h), (False, 1 - h)):
                cmd = acc and y == -1
                attempt += pw * py * pa * cmd
                for flip, pf in ((True, s if cmd else 0.0), (False, 1 - s if cmd else 1.0)):
                    for xi, pxi in ((1, (1 + c) / 2), (-1, (1 - c) / 2)):
                        after += pw * py * pa * pf * pxi * w * (-1 if flip else 1) * xi
    return after, attempt


def task_quantities(N, q, c=C_BATH, nu=NU, h=H_GATE):
    s = gate_s(N)
    Lam = c * (1 - h * s)
    B = c * h * s * nu
    mstar = B / (1 - Lam)
    L = 0.5 - (1 - q) * mstar / 2
    p = h / 2 * (1 - (1 - q) * nu * mstar)
    return dict(N=N, s=s, eps=1 - s, Lambda=Lam, B=B, m_matched=mstar, loss=L, coupling_rate=p,
                successful_flip_rate=s * p, lam2=math.pi ** 2 / (16 * N),
                added_field_energy=p * math.pi ** 2 / (16 * N), incoming_energy=N)


def binary_entropy_rel(m, mstar):
    p, r = (1 + m) / 2, (1 + mstar) / 2
    out = 0.0
    for a, bb in ((p, r), (1 - p, 1 - r)):
        if a > 0:
            out += a * math.log(a / bb)
    return out


def check_task():
    q32 = float(q_fraction(32))
    rows = []
    rec_err = 0.0
    for N in (1.0, 4.0, 16.0, 64.0):
        s = gate_s(N)
        for matched in (True, False):
            for m in (-0.7, 0.0, 0.55):
                after, att = enumerate_step(s, matched, m)
                Lam = C_BATH * (1 - H_GATE * s)
                pred = Lam * m + (C_BATH * H_GATE * s * NU if matched else 0.0)
                pred_att = H_GATE / 2 * (1 - (NU * m if matched else 0.0))
                rec_err = max(rec_err, abs(after - pred), abs(att - pred_att))
        cal = task_quantities(N, q32)
        unc = task_quantities(N, 0.5)
        rows.append(dict(calibrated=cal, uncalibrated=unc,
                         coupling_ratio=cal["coupling_rate"] / unc["coupling_rate"]))
    assert rec_err < 1e-14
    # contraction and Lyapunov along a matched trajectory (N=16)
    N = 16.0
    tq = task_quantities(N, 0.0)
    m, ms = -0.9, tq["m_matched"]
    dists, kls = [], []
    for t in range(14):
        dists.append(abs(m - ms))
        kls.append(binary_entropy_rel(m, ms))
        m, _ = enumerate_step(tq["s"], True, m)
    ratios = [dists[i + 1] / dists[i] for i in range(len(dists) - 1)]
    assert max(abs(r - tq["Lambda"]) for r in ratios) < 1e-9
    assert all(kls[i + 1] < kls[i] for i in range(len(kls) - 1))
    # finite window, N=16, n=32, T=60
    s = gate_s(N)
    Lam, B = C_BATH * (1 - H_GATE * s), C_BATH * H_GATE * s * NU
    T = 60
    closed = H_GATE / 2 * (T - (1 - q32) * NU * B / (1 - Lam) * (T - (1 - Lam ** T) / (1 - Lam)))
    mm, direct = 0.0, 0.0
    for t in range(T):
        direct += H_GATE / 2 * (1 - (1 - q32) * NU * mm)
        mm = Lam * mm + B
    assert abs(closed - direct) < 1e-12
    # compensated randomization
    tw = {}
    for Nn in (1.0, 16.0):
        sN = gate_s(Nn)
        ptw = 1 / (2 * sN)
        rho = (I2 + 0.3 * Z + 0.2 * X) / 2
        gate = sN * X @ rho @ X + (1 - sN) * rho
        err = np.max(abs((1 - ptw) * rho + ptw * gate - (rho + X @ rho @ X) / 2))
        naive = 0.5 * rho + 0.5 * gate
        tw[str(Nn)] = dict(trigger_probability=ptw, exact_twirl_error=float(err),
                           naive_half_residual_Z=float(np.real(np.trace(naive @ Z))))
        assert err < 1e-15
    # finite-precision coin: k-bit rounding of 1/(2s)
    k = 20
    sN = gate_s(16.0)
    ptw = 1 / (2 * sN)
    pk = round(ptw * 2 ** k) / 2 ** k
    per_step = abs(sN * pk - 0.5)
    worst_bound = 33 * sN * 2 ** (-k - 1)
    assert per_step <= sN * 2 ** (-k - 1) + 1e-18
    # active two-read law
    law_err = 0.0
    for sN in (gate_s(1.0), gate_s(16.0)):
        for matched in (True, False):
            law = {(a, bq): 0.0 for a in (1, -1) for bq in (1, -1)}
            for w in (1, -1):
                for y1 in (1, -1):
                    p1 = 0.5 * (1 + y1 * w * (NU if matched else 0)) / 2
                    for flip, pf in ((True, sN if y1 == -1 else 0.0), (False, 1 - sN if y1 == -1 else 1.0)):
                        for xi, pxi in ((1, (1 + C_BATH) / 2), (-1, (1 - C_BATH) / 2)):
                            wn = w * (-1 if flip else 1) * xi
                            for y2 in (1, -1):
                                law[(y1, y2)] += p1 * pf * pxi * (1 + y2 * wn * (NU if matched else 0)) / 2
            for (y1, y2), pr in law.items():
                pred = 0.25 * (1 + (C_BATH * NU ** 2 * y2 * (sN + (1 - sN) * y1) if matched else 0))
                law_err = max(law_err, abs(pr - pred))
    assert law_err < 1e-15
    # record-drive condition L* = .2
    Lstar = 0.2
    frontier = []
    for Nn in (1.0, 4.0, 16.0, 64.0):
        sN = gate_s(Nn)
        known = 0.5 - C_BATH * H_GATE * sN * NU / (2 * (1 - C_BATH + C_BATH * H_GATE * sN))
        qcap = 1 - (1 - 2 * Lstar) * (1 - C_BATH + C_BATH * H_GATE * sN) / (C_BATH * H_GATE * sN * NU)
        nmin = None
        if qcap > 0:
            nmin = next(n for n in range(500) if float(q_fraction(n)) <= qcap)
            assert nmin == 0 or float(q_fraction(nmin - 1)) > qcap
        frontier.append(dict(N=Nn, known_interface_loss=known, q_cap=qcap, min_blocks=nmin))
    m_t = 1 - 2 * Lstar
    s_req = m_t * (1 - C_BATH) / (C_BATH * H_GATE * ((1 - q32) * NU - m_t))
    eps_req = 1 - s_req
    n_coh_req = -math.pi ** 2 / (8 * math.log(2 * s_req - 1))
    grid = Grid()
    n_exact_req, lam_exact_req = exact_optimum(eps_req, grid)
    energy_req = dict(s_required=s_req, eps_required=eps_req, coherent_N=n_coh_req,
                      gaussian_N=n_gauss(eps_req), exact_optimum_N=n_exact_req,
                      exact_optimum_lambda=lam_exact_req, universal_bound_N=bound0(eps_req),
                      gaussian_N_plus_work=n_gauss_work(eps_req), universal_bound_N_plus_work=bound1(eps_req))
    # calibration-phase accounting for N=16, n=32
    sN = gate_s(16.0)
    cal_acc = dict(randomization_opportunities=33, expected_couplings=33 / (2 * sN),
                   incoming_energy=33 * 16.0, expected_switch_work=33 * (math.pi ** 2 / 256) / (2 * sN),
                   calibration_reads=64)
    return dict(q32=q32, q32_fraction=str(q_fraction(32)), recursion_error=rec_err, table=rows,
                contraction_ratio_max_error=max(abs(r - tq["Lambda"]) for r in ratios),
                lyapunov_relative_entropy_first=kls[:5], finite_window=dict(T=T, expected_couplings=closed),
                twirl=tw, finite_precision=dict(k=k, per_step_deviation=per_step, bound_33=worst_bound),
                active_law_error=law_err, frontier=frontier, energy_required_32_blocks=energy_req,
                calibration_accounting=cal_acc)


# --------------------------------------------- F reuse of one drive mode
def check_reuse():
    N = 16.0
    lam = np.pi / (4 * np.sqrt(N))
    alpha = np.sqrt(N)
    dim = 100
    b, bd = ops(dim)
    Q = b + bd
    XI = np.kron(X, I2)
    IX = np.kron(I2, X)
    U = expm(-1j * lam * np.kron(XI + IX, Q))
    ket = coherent(alpha, dim)
    up = np.array([1, 0], complex)
    w = np.kron(np.outer(up, up), np.outer(up, up))
    out = U @ np.kron(w, np.outer(ket, ket.conj())) @ U.conj().T
    two = np.einsum("aibi->ab", out.reshape(4, dim, 4, dim))
    z1 = np.real(np.trace(two @ np.kron(Z, I2)))
    z2 = np.real(np.trace(two @ np.kron(I2, Z)))
    z12 = np.real(np.trace(two @ np.kron(Z, Z)))
    s = (1 + np.exp(-2 * lam ** 2)) / 2
    pred_marg = 1 - 2 * s
    pred_z12 = (1 + np.exp(-8 * lam ** 2)) / 2
    assert abs(z1 - pred_marg) < 1e-10 and abs(z2 - pred_marg) < 1e-10 and abs(z12 - pred_z12) < 1e-10
    # joint failure probability: failure means Z stays +1
    p_fail1 = (1 + z1) / 2
    p_fail_both = (1 + z1 + z2 + z12) / 4
    return dict(N=N, lam=lam, Z1=z1, Z2=z2, Z1Z2=z12, independent_product=float(pred_marg ** 2),
                predicted_Z1Z2=float(pred_z12), single_failure=float(p_fail1),
                joint_failure=float(p_fail_both), independent_joint_failure=float(p_fail1 ** 2))


def main():
    out = dict(channel=check_channel(), field=check_field_and_cross(), switch=check_switch(),
               energy=check_energy_theorem(), classical=check_classical(), task=check_task(), reuse=check_reuse())
    OUT.write_text(json.dumps(out, indent=2, default=lambda o: str(o)) + "\n", encoding="utf-8")
    print("wrote", OUT)
    for r in out["energy"]["table"]:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print(json.dumps(out["task"]["energy_required_32_blocks"], indent=1))


if __name__ == "__main__":
    main()
