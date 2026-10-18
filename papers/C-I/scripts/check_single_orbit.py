"""Finite diagnostics only: no Type-III simulation or hardware certificate."""
import json
import numpy as np
from scipy.integrate import simpson, solve_ivp


def bump(u, order=0):
    u = np.asarray(u, dtype=float)
    out = np.zeros_like(u)
    good = (u > 0) & (u < 1)
    z = u[good]
    q = z * (1-z)
    g = np.exp(4-1/q)
    l1 = (1-2*z)/q**2
    l2 = -2/q**2-2*(1-2*z)**2/q**3
    out[good] = g if order == 0 else g*l1 if order == 1 else g*(l1*l1+l2)
    return out


def inverse_flow_and_jacobian(points, time):
    n = len(points)
    def rhs(t, pair):
        y, jac = pair[:n], pair[n:]
        return np.r_[bump(y), bump(y, 1)*jac]
    sol = solve_ivp(rhs, (0, -time), np.r_[points, np.ones(n)],
                    method='DOP853', rtol=1e-12, atol=1e-13)
    assert sol.success
    return sol.y[:n, -1], sol.y[n:, -1]


def main():
    us = np.linspace(-.05, 1.4, 1801)
    c = .35
    bracket = bump(us)*bump(us-c, 1)-bump(us, 1)*bump(us-c)
    push = []
    for t in [.08, .04, .02, .01]:
        pre, inverse_jac = inverse_flow_and_jacobian(us, t)
        pushed = bump(pre-c)/inverse_jac
        quotient = (bump(us-c)-pushed)/t
        err = float(np.max(np.abs(quotient-bracket)))
        push.append(dict(time=t, error=err, error_over_time=err/t))
    assert push[-1]['error'] < push[0]['error']/5

    us = np.linspace(1.1, 3.2, 701)
    kernels = []
    for eps in [.4, .2, .1, .05]:
        w = np.linspace(1-eps, 1, 4001)
        k = bump(w)*bump(w-1+eps, 1)-bump(w, 1)*bump(w-1+eps)
        mass = float(simpson(k, x=w))
        assert mass > 0 and np.min(k) >= 0
        K = k/mass
        # Actual permitted integral: c=u-w>=0 on h(c+beta)'s support.
        # h(u)=bump(u-1.5), beta=1; no kernel shifted to zero.
        errors = []
        for order in [0, 1, 2]:
            formed = simpson(K[None, :]*bump(us[:, None]-w[None, :]+1-1.5, order),
                             x=w, axis=1)
            errors.append(float(np.max(np.abs(formed-bump(us-1.5, order)))))
        kernels.append(dict(epsilon=eps, mass=mass, inverse_mass=1/mass,
                            C0_C1_C2_errors=errors, minimum_allowed_shift=.5))
    for i in range(3):
        assert kernels[-1]['C0_C1_C2_errors'][i] < kernels[0]['C0_C1_C2_errors'][i]/3

    x = np.linspace(.3, 10, 4001)
    coordinate_resid = 0
    for lam in [.2, 1, 5]:
        f = lambda y: y*bump(np.log(y)-1)
        coordinate_resid = max(coordinate_resid,
                              float(np.max(np.abs(lam*f(x/lam)-x*bump(np.log(x)-np.log(lam)-1)))))
    assert coordinate_resid < 1e-13
    print(json.dumps(dict(pushforward_difference_quotient=push,
                          positive_shift_kernels=kernels,
                          log_pushforward_residual=coordinate_resid,
                          scope='Finite C0/C1/C2/sign diagnostics; analytic proof supplies all smooth and operator closures.'), indent=2))


if __name__ == '__main__':
    main()
