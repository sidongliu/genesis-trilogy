"""c9: finite-size transfer functions for a single spatial Fourier mode (conformally flat representative,
h_ij = 2 phi delta_ij, phi = e^{i p.x}, tau = 2(d-1) p^2 phi). The constructed functional F0 = A - (d-1)V/R has
exactly the CHM transfer f(z) = Gamma(d/2+2)(2/z)^{d/2+1} J_{d/2+1}(z); the area at fixed geodesic radius has
transfer f_A(z), normalized to 1 at z = 0. Computed from the exact linearized formulas with the spherical mean
M(s) = Gamma(d/2)(2/(ps))^{d/2-1} J_{d/2-1}(ps). Deterministic."""
import numpy as np
from scipy.special import jv, gamma
from scipy.integrate import quad


def Mmean(s, p, d):
    x = p*s
    if x < 1e-8:
        return 1.0
    return gamma(d/2)*(2/x)**(d/2-1)*jv(d/2-1, x)


def fCHM(z, d):
    return gamma(d/2+2)*(2/z)**(d/2+1)*jv(d/2+1, z)


def deltas(p, R, d):
    # per unit Omega and unit phi_hat:
    # dA = (d-1)[R^{d-1} M(R) - R^{d-2} int_0^R M ds],  dV = -R^{d-1} int_0^R M ds + d int_0^R s^{d-1} M ds
    IM = quad(lambda s: Mmean(s, p, d), 0, R, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    IsM = quad(lambda s: s**(d-1)*Mmean(s, p, d), 0, R, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    dA = (d-1)*(R**(d-1)*Mmean(R, p, d) - R**(d-2)*IM)
    dV = -R**(d-1)*IM + d*IsM
    return dA, dV


for d in (2, 3, 4):
    R = 1.0
    print(f"d={d}:   z     f_CHM(z)    F0/leading  f_A(z)      f_A/f_CHM - 1")
    for z in (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        p = z/R
        dA, dV = deltas(p, R, d)
        F0 = dA - (d-1)/R*dV
        tau_hat = 2*(d-1)*p**2
        lead0 = -0.5*R**(d+1)/(d*(d+2))*tau_hat      # leading term of F0: -(1/2) int w tau / Omega
        leadA = lead0*(d+2)/3                         # leading term of the fixed-radius area (c3: ratio (d+2)/3)
        f0 = F0/lead0
        fA = dA/leadA
        print(f"      {z:4.2f}  {fCHM(z, d):.8f}  {f0:.8f}  {fA:.8f}  {fA/fCHM(z, d)-1:+.3e}")
    c2A = -(3*(d+4)/(5*(d+2)))/(2*(d+4))
    print(f"   O(z^2) coefficients: f_A {c2A:.6f}, f_CHM {-1/(2*(d+4)):.6f}")
