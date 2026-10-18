"""Checks for the HAFF-D candidate (agent A, 2026-10-04).

Own implementation. Imports only the sibling qrb_checks.py (same folder, same author).
  J  JT: covariant equations in the stated convention, retarded solution, invariant,
     advanced-minus-retarded homogeneous difference, balance law, vacuum-density response
  P  packet: moments of both quadrature profiles, tails, divergence of third moment
  R  response table: delta C(p) for calibrated / uncalibrated coupling rates, beam share,
     quadratic/linear ratio, branch offset; direct quadrature cross-check
  K  command carrier: phase-encoded commands (flip: real alpha, identity: i*alpha, coupling always on)
Run: python3 haffd_checks.py
"""
from pathlib import Path
import importlib.util
import json
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.linalg import expm

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("qrb", HERE / "qrb_checks.py")
qrb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qrb)
OUT = HERE / "haffd_checks_output.json"
C_BATH, NU, H_GATE = qrb.C_BATH, qrb.NU, qrb.H_GATE


# ------------------------------------------------------------------ J  JT
def jt_symbolic():
    u, v, L, k, H0, drho = sp.symbols("u v L k H0 delta_rho", real=True)
    D = 1 + u * v
    coords = (u, v)
    g = sp.Matrix([[0, -2 * L ** 2 / D ** 2], [-2 * L ** 2 / D ** 2, 0]])
    ginv = g.inv()

    def christoffel(a, b, c):
        return sum(ginv[a, d] * (sp.diff(g[d, b], coords[c]) + sp.diff(g[d, c], coords[b])
                                 - sp.diff(g[b, c], coords[d])) for d in range(2)) / 2

    Gam = [[[sp.simplify(christoffel(a, b, c)) for c in range(2)] for b in range(2)] for a in range(2)]

    def E(Phi):
        dd = sp.Matrix(2, 2, lambda m, n: sp.diff(Phi, coords[m], coords[n])
                       - sum(Gam[a][m][n] * sp.diff(Phi, coords[a]) for a in range(2)))
        box = sum(ginv[m, n] * dd[m, n] for m in range(2) for n in range(2))
        return sp.simplify(dd - g * box + g * Phi / L ** 2)

    # background vacuum solution
    Phibar = H0 * (1 - u * v) / D
    Ebar = E(Phibar)
    assert all(sp.simplify(x) == 0 for x in Ebar)
    # reduced component equations match the null forms used in the paper
    Phi = sp.Function("Phi")(u, v)
    Eg = E(Phi)
    uu_form = sp.simplify(Eg[0, 0] - (sp.diff(Phi, u, 2) + 2 * v / D * sp.diff(Phi, u)))
    vv_form = sp.simplify(Eg[1, 1] - (sp.diff(Phi, v, 2) + 2 * u / D * sp.diff(Phi, v)))
    uv_form = sp.simplify(Eg[0, 1] + (sp.diff(Phi, u, v) + 2 * Phi / D ** 2))
    assert uu_form == 0 and vv_form == 0 and uv_form == 0
    # vacuum-density shift: T = -drho g  ->  constant delta Phi = k L^2 drho solves E = -k T
    dPhi = k * L ** 2 * drho
    Evac = E(dPhi) - (-k * (-drho * g))
    assert all(sp.simplify(x) == 0 for x in Evac)
    # retarded solution
    A, B = sp.Function("A")(u), sp.Function("B")(u)
    F = sp.symbols("F", real=True)
    phi = (H0 * (1 - u * v) + A + v * B) / D
    repl = {sp.diff(A, u, 2): -k * F, sp.diff(B, u, 2): -k * u * F, sp.diff(B, u): u * sp.diff(A, u) - A}
    res = [sp.diff(phi, u, 2) + 2 * v / D * sp.diff(phi, u) + k * F,
           sp.diff(phi, v, 2) + 2 * u / D * sp.diff(phi, v),
           sp.diff(phi, u, v) + 2 * phi / D ** 2]
    res = [sp.simplify(r.subs(repl)) for r in res]
    assert all(r == 0 for r in res)
    E0, E1, E2 = sp.symbols("E0 E1 E2", real=True)
    after = phi.subs({A: -k * (u * E0 - E1), B: -k * (u * E1 - E2)})
    Cinv = sp.simplify(after ** 2 + D ** 2 * sp.diff(after, u) * sp.diff(after, v))
    assert sp.simplify(Cinv - ((H0 + k * E1) ** 2 - k ** 2 * E0 * E2)) == 0
    # scalar C = Phi^2 - L^2 (grad Phi)^2 equals Phi^2 + D^2 Phi_u Phi_v in this metric
    grad2 = sum(ginv[m, n] * sp.diff(after, coords[m]) * sp.diff(after, coords[n]) for m in range(2) for n in range(2))
    assert sp.simplify(after ** 2 - L ** 2 * grad2 - Cinv) == 0
    # balance law dC/du = k F (2 H0 u + u A - B) on v=... (holds for all v)
    Cgen = phi ** 2 + D ** 2 * sp.diff(phi, u) * sp.diff(phi, v)
    dC = sp.diff(Cgen, u)
    dC = dC.subs(repl)
    bal = sp.simplify(dC - k * F * (2 * H0 * u + u * A - B))
    bal = sp.simplify(bal.subs(repl))
    assert bal == 0
    return dict(component_forms="E_uu, E_vv, E_uv reduce to the null forms", retarded_residuals=[str(r) for r in res],
                asymptotic_invariant=str(sp.expand((H0 + k * E1) ** 2 - k ** 2 * E0 * E2)),
                vacuum_density_response="delta Phi = kappa L^2 delta rho", balance_law="dC/du = kappa F (2 H0 u + u A - B)")


def advanced_minus_retarded():
    """A_- - A_+ = -k(u E0 - E1), B_- - B_+ = -k(u E1 - E2) for a test source."""
    k = 0.3
    F = lambda z: np.exp(-(z - 1.0) ** 2) * (1 + 0.2 * z)
    E = [quad(lambda z: z ** j * F(z), -np.inf, np.inf)[0] for j in range(3)]
    worst = 0.0
    for uu in (-1.0, 0.5, 2.0):
        Am = -k * quad(lambda z: (uu - z) * F(z), -np.inf, uu)[0]
        Bm = -k * quad(lambda z: z * (uu - z) * F(z), -np.inf, uu)[0]
        Ap = -k * quad(lambda z: (z - uu) * F(z), uu, np.inf)[0]
        Bp = -k * quad(lambda z: z * (z - uu) * F(z), uu, np.inf)[0]
        worst = max(worst, abs((Am - Ap) + k * (uu * E[0] - E[1])), abs((Bm - Bp) + k * (uu * E[1] - E[2])))
    assert worst < 1e-10
    return dict(max_error=worst)


# ------------------------------------------------------------------ P  packet
def psi(u, a, u0):
    return -1j * a / np.sqrt(np.pi) / (a + 1j * (u - u0)) ** 2


def packet_checks():
    rows = []
    for a, u0 in ((1.0, 3.0), (0.7, 2.0), (2.0, -1.0)):
        prof = {"Re": lambda u: 4 * psi(u, a, u0).real ** 2, "Im": lambda u: 4 * psi(u, a, u0).imag ** 2}
        mom = {}
        for key, f in prof.items():
            mom[key] = [quad(lambda u: u ** j * f(u), -np.inf, np.inf, epsabs=1e-12, epsrel=1e-12, limit=400)[0]
                        for j in range(3)]
        target = np.array([1, u0, u0 ** 2 + a ** 2]) / a
        err = max(np.max(abs(np.array(mom["Re"]) - target)), np.max(abs(np.array(mom["Im"]) - target)))
        assert err < 1e-8
        # tails
        Ubig = 1e4
        tail_im = (Ubig - u0) ** 4 * psi(Ubig, a, u0).imag ** 2
        tail_re = (Ubig - u0) ** 6 * psi(Ubig, a, u0).real ** 2
        # third moment of the Im profile: partial integrals grow like log
        third = [quad(lambda u: u ** 3 * prof["Im"](u), -R, R, limit=800, epsabs=1e-10)[0]
                 + 0 for R in (1e2, 1e3, 1e4)]
        third_pos = [quad(lambda u: u ** 3 * prof["Im"](u), u0, R, limit=800)[0] for R in (1e2, 1e3, 1e4)]
        rows.append(dict(a=a, u0=u0, Re_moments=mom["Re"], Im_moments=mom["Im"], max_error=float(err),
                         u4_Impsi2_at_1e4=float(tail_im), a2_over_pi=a * a / np.pi,
                         u6_Repsi2_at_1e4=float(tail_re), Im_third_moment_halfline=third_pos))
        # log growth: increments per decade approximately constant (4 a^2/pi * ln 10)
        inc = [third_pos[1] - third_pos[0], third_pos[2] - third_pos[1]]
        assert abs(inc[1] - inc[0]) < 0.05 * abs(inc[0]) + 1e-6
    return rows


# ------------------------------------------------------------------ R  response
def Cinf(A, a=1.0, u0=3.0, H0=1.0, kappa=1e-4):
    return H0 ** 2 + 2 * kappa * H0 * u0 * A / a - kappa ** 2 * A ** 2


def dC(p, N, a=1.0, u0=3.0, H0=1.0, kappa=1e-4):
    x = math.pi ** 2 / (16 * N)
    return p * x * (2 * kappa * H0 * u0 / a - kappa ** 2 * (2 * N + p * x))


def response_table():
    q32 = float(qrb.q_fraction(32))
    rows = []
    for N in (1.0, 4.0, 16.0, 64.0):
        cal, unc = qrb.task_quantities(N, q32), qrb.task_quantities(N, 0.5)
        p1, p0 = cal["coupling_rate"], unc["coupling_rate"]
        x = math.pi ** 2 / (16 * N)
        d0, d1 = dC(p0, N), dC(p1, N)
        # consistency with the invariant
        assert abs((Cinf(N + p1 * x) - Cinf(N)) - d1) < 1e-15
        beam = Cinf(N) - Cinf(0)
        lin = p1 * x * (2e-4 * 3 - 2e-8 * N)
        quadt = -(1e-4) ** 2 * (p1 * x) ** 2
        rows.append(dict(N=N, eps=1 - cal["s"], p_uncal=p0, p_cal=p1, dC_uncal=d0, dC_cal=d1,
                         dC_ratio=d1 / d0, p_ratio=p1 / p0, coupling_share_of_beam_cal=d1 / beam,
                         coupling_share_of_beam_uncal=d0 / beam, quad_over_linear_cal=quadt / lin,
                         branch_offset_cal=-(1e-4) ** 2 * x * x * p1 * (1 - p1)))
    # direct quadrature for N=16 calibrated: mean source T_in + p F_g with a=1,u0=3
    N = 16.0
    p1 = rows[2]["p_cal"]
    x = math.pi ** 2 / (16 * N)
    Fmean = lambda u: 4 * N * psi(u, 1.0, 3.0).real ** 2 + p1 * 4 * x * psi(u, 1.0, 3.0).imag ** 2
    E = [quad(lambda u: u ** j * Fmean(u), -np.inf, np.inf, epsabs=1e-12, epsrel=1e-12, limit=400)[0] for j in range(3)]
    kappa, H0 = 1e-4, 1.0
    C_direct = (H0 + kappa * E[1]) ** 2 - kappa ** 2 * E[0] * E[2]
    assert abs(C_direct - Cinf(N + p1 * x)) < 1e-12
    # larger kappa, N=16 (sensitivity of the ratio)
    kap_rows = []
    for kap in (1e-2, 5e-2):
        cal, unc = qrb.task_quantities(16.0, q32), qrb.task_quantities(16.0, 0.5)
        r = dC(cal["coupling_rate"], 16.0, kappa=kap) / dC(unc["coupling_rate"], 16.0, kappa=kap)
        kap_rows.append(dict(kappa=kap, kappa_N=kap * 16, dC_ratio=r,
                             p_ratio=cal["coupling_rate"] / unc["coupling_rate"]))
    return dict(parameters=dict(a=1.0, u0=3.0, H0=1.0, kappa=1e-4), table=rows,
                direct_quadrature_C=C_direct, kappa_sensitivity=kap_rows)


# ------------------------------------------------------------------ K  command carrier
def carrier_checks():
    N = 16.0
    lam = math.pi / (4 * math.sqrt(N))
    alpha = math.sqrt(N)
    dim = 120
    b, bd = qrb.ops(dim)
    U = expm(-1j * lam * np.kron(qrb.X, b + bd))
    # identity command: input i*alpha -> channel flips with probability eps
    ket = qrb.coherent(1j * alpha, dim)
    rho = (qrb.I2 + qrb.Z) / 2
    out = U @ np.kron(rho, np.outer(ket, ket.conj())) @ U.conj().T
    spin = np.einsum("aibi->ab", out.reshape(2, dim, 2, dim))
    zmean = float(np.real(np.trace(spin @ qrb.Z)))
    s = qrb.gate_s(N)
    assert abs(zmean - (2 * s - 1)) < 1e-10  # stays +1 except flip with prob 1-s
    # mean field energy of identity-branch input equals flip-branch input
    n_id = float(np.real(ket.conj() @ bd @ b @ ket))
    # task recursion with phase-encoded commands, enumerated
    def step(m, matched):
        after = 0.0
        for w in (1, -1):
            pw = (1 + w * m) / 2
            for y in (1, -1):
                py = (1 + y * w * (NU if matched else 0)) / 2
                for acc, pa in ((True, H_GATE), (False, 1 - H_GATE)):
                    cmd = acc and y == -1
                    pflip = s if cmd else 1 - s
                    for flip, pf in ((True, pflip), (False, 1 - pflip)):
                        for xi, px in ((1, (1 + C_BATH) / 2), (-1, (1 - C_BATH) / 2)):
                            after += pw * py * pa * pf * px * w * (-1 if flip else 1) * xi
        return after
    err = 0.0
    for m in (-0.5, 0.0, 0.7):
        pred = C_BATH * (2 * s - 1) * ((1 - H_GATE) * m + H_GATE * NU)
        err = max(err, abs(step(m, True) - pred))
    assert err < 1e-14
    lam_pe = C_BATH * (2 * s - 1) * (1 - H_GATE)
    B_pe = C_BATH * (2 * s - 1) * H_GATE * NU
    loss_known_pe = 0.5 - B_pe / (2 * (1 - lam_pe))
    gated = qrb.task_quantities(N, 0.0)
    # sources: flip branch 4N(Re psi)^2 + F_g, identity branch 4N(Im psi)^2 + F_g: same E0..E2
    x = lam ** 2
    E_flip = [quad(lambda u: u ** j * (4 * N * psi(u, 1, 3).real ** 2 + 4 * x * psi(u, 1, 3).imag ** 2),
                   -np.inf, np.inf, epsabs=1e-12, epsrel=1e-12, limit=400)[0] for j in range(3)]
    E_id = [quad(lambda u: u ** j * (4 * N * psi(u, 1, 3).imag ** 2 + 4 * x * psi(u, 1, 3).imag ** 2),
                 -np.inf, np.inf, epsabs=1e-12, epsrel=1e-12, limit=400)[0] for j in range(3)]
    assert max(abs(e1 - e2) for e1, e2 in zip(E_flip, E_id)) < 1e-8
    # local dilaton numerator A(u) differs between the two branch sources at finite u
    kappa = 1e-4
    def A_of(uu, prof):
        return -kappa * quad(lambda z: (uu - z) * prof(z), -np.inf, uu, epsabs=1e-13, limit=400)[0]
    flip_prof = lambda z: 4 * N * psi(z, 1, 3).real ** 2
    id_prof = lambda z: 4 * N * psi(z, 1, 3).imag ** 2
    A_diff = {str(uu): A_of(uu, flip_prof) - A_of(uu, id_prof) for uu in (2.0, 3.0, 4.0, 30.0)}
    assert abs(A_diff["3.0"]) > 1e-6
    # per-opportunity switching work: gated p*lam^2 vs always-on lam^2
    return dict(identity_branch_Z_mean=zmean, two_s_minus_one=2 * s - 1, n_identity_input=n_id,
                recursion_error=err, phase_encoded_Lambda=lam_pe, phase_encoded_B=B_pe,
                phase_encoded_known_loss=loss_known_pe, gated_known_loss=gated["loss"],
                gated_known_rate=gated["coupling_rate"], E_flip=E_flip, E_identity=E_id,
                dilaton_A_difference=A_diff, work_per_opportunity_gated_known=gated["coupling_rate"] * x,
                work_per_opportunity_always_on=x)


def main():
    out = dict(jt=jt_symbolic(), advanced_minus_retarded=advanced_minus_retarded(), packet=packet_checks(),
               response=response_table(), carrier=carrier_checks())
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT)
    for r in out["response"]["table"]:
        print({k: (float("%.10g" % v) if isinstance(v, float) else v) for k, v in r.items()})
    print(out["response"]["kappa_sensitivity"])
    print({k: v for k, v in out["carrier"].items() if k not in ("E_flip", "E_identity")})
    print(out["packet"][0])


if __name__ == "__main__":
    main()
