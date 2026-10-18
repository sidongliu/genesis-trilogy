"""Independent algebra checks; no field/support trajectory is asserted."""
import json
import numpy as np
from fractions import Fraction as Q


def initial_time_current():
    rng = np.random.default_rng(312)
    n = 6
    m = rng.normal(size=(n, n))
    stiffness = m.T @ m + np.eye(n)
    hess = np.block([[stiffness, np.zeros((n, n))],
                     [np.zeros((n, n)), np.eye(n)]])
    jmat = np.block([[np.zeros((n, n)), np.eye(n)],
                     [-np.eye(n), np.zeros((n, n))]])
    qcov = np.diag(np.linspace(.2, .7, n))
    pcov = np.diag(np.linspace(.3, .9, n))
    covariance = np.block([[qcov, np.zeros((n, n))],
                           [np.zeros((n, n)), pcov]])
    mean = np.r_[np.zeros(n), np.arange(1, n + 1)]
    worst = 0.
    for _ in range(20):
        bq = rng.normal(size=(n, n))
        bp = rng.normal(size=(n, n))
        bq = bq.T @ bq
        bp = bp.T @ bp
        current = np.block([[bq, np.zeros((n, n))],
                            [np.zeros((n, n)), bp]])
        # Heisenberg z_dot=J G z, B_dot expectation, Weyl ordering.
        gdot = (jmat @ hess).T @ current + current @ (jmat @ hess)
        value = (np.trace(gdot @ covariance) + mean @ gdot @ mean) / 2
        worst = max(worst, abs(value))
    return {"time_current_commutator_expectation_max": worst,
            "meaning": "arbitrary q²+p² local energy current, qmean=qp=0"}


def feedback_mean_jet():
    # epsilon = gamma*h_s. At gamma=0, d_h<Y_S>=2 Phi*t+O(t³).
    # Only the displayed linear sensor term can enter the branch-dependent
    # t⁴ coefficient below; its t³ term multiplies identical leading clocks.
    b, inertia, omega = Q(101, 100), Q(100), Q(7, 5)
    nu_c, nu_u, om, phi = Q(3, 2), Q(9, 2), Q(4, 5), Q(30)
    lam, gain = Q(3, 5), Q(1, 5)
    def branch(a):
        c0, u0 = [Q(0), om], [Q(0), Q(0)]
        dc, du = [Q(0), Q(0)], [Q(0), Q(0)]
        a2 = nu_c+a*a*b/(inertia*omega**2)
        for j in range(6):
            cprev = c0[j-1] if j else Q(0)
            uprev = u0[j-1] if j else Q(0)
            crhs = -a2*c0[j]-a*b*u0[j]/inertia
            urhs = -nu_u*u0[j]-a*b*c0[j]
            dcrhs = (-a2*dc[j]-a*b*du[j]/inertia
                      -2*phi*(b*uprev/inertia
                               +2*a*b*cprev/(inertia*omega**2)))
            durhs = -nu_u*du[j]-a*b*dc[j]-2*phi*b*cprev
            den = (j+1)*(j+2)
            for arr, rhs in [(c0, crhs), (u0, urhs), (dc, dcrhs), (du, durhs)]:
                arr.append(rhs/den)
        return du[6]*30
    contrast = branch(lam+gain)-branch(lam-gain)
    expected = 8*lam*gain*b*b*phi*om/(3*inertia*omega**2)
    assert contrast == expected
    return {"coherent_complete_material_accel_eps_t4_contrast": str(contrast),
            "exact_expected_formula": "8*lambda*g*b^2*Phi*Omega/(3*I*omega^2)",
            "exact_rational_residual": str(contrast-expected),
            "scope": "one-mode means at common prescribed support; finite-L transfer needs EL power count"}


def sign_certificate():
    mu, omega, lam, gain, om = .3, 1.4, .6, .2, .8
    r1 = (mu*mu/(2*mu)+omega*omega*(1/(2*mu)+1/(2*omega)))/(om*om)
    r2 = 2*(lam*lam+gain*gain)/(2*mu*omega*omega*om*om)
    beta = 1.01
    inertia = 100
    upper = -1 + beta*r1/inertia + beta*r2/inertia**2
    assert upper < -.9349
    return {"B1_over_D_upper_flat": r1, "B2_over_D_upper_flat": r2,
            "beta_upper": beta, "I": inertia, "d2_over_D_strict_upper": upper}


if __name__ == "__main__":
    print(json.dumps({"initial_theta": initial_time_current(),
                      "finite_sign": sign_certificate(),
                      "feedback": feedback_mean_jet()}, indent=2))
