"""Full-continuum scattering quadrature diagnostics, not nonlinear wall evolution."""
import json
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp, simpson
from numpy.polynomial.legendre import leggauss

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.diag([1., -1.]).astype(complex)
WIDTH, SPEED, AREA = 1., .7, 1.2
X = np.linspace(0., WIDTH, 1001)


def step(z):
    z = np.asarray(z)
    out = np.zeros_like(z, dtype=float)
    out[z >= 1] = 1.
    mask = (z > 0) & (z < 1)
    a, b = np.exp(-1/z[mask]), np.exp(-1/(1-z[mask]))
    out[mask] = a/(a+b)
    return out


def slope(z):
    z = np.asarray(z)
    out = np.zeros_like(z, dtype=float)
    mask = (z > 0) & (z < 1)
    s = step(z[mask])
    out[mask] = s*(1-s)*(1/z[mask]**2+1/(1-z[mask])**2)
    return out


def rho(z):
    return step(z/.2)*step((1-z)/.2)


NORMAL = simpson(rho(X/WIDTH), x=X/WIDTH)
MASS = SPEED*AREA/WIDTH*rho(X/WIDTH)/NORMAL
MPRIME = (SPEED*AREA/WIDTH**2/NORMAL
          *(slope(X/WIDTH/.2)*step((1-X/WIDTH)/.2)
            -step(X/WIDTH/.2)*slope((1-X/WIDTH)/.2))/.2)


@lru_cache(maxsize=1024)
def modes(energy):
    def rhs(x, flat):
        mass = SPEED*AREA/WIDTH*float(rho(np.array(x/WIDTH)))/NORMAL
        return ((1j*energy*SZ+mass*SY)/SPEED
                @ flat.reshape(2, 2)).reshape(-1)
    ode = solve_ivp(rhs, [0, WIDTH], np.eye(2, dtype=complex).reshape(-1),
                    method="DOP853", rtol=2e-10, atol=2e-12, dense_output=True)
    assert ode.success
    transfer = ode.sol(X).T.reshape(-1, 2, 2)
    end = transfer[-1]
    rleft, transmission = -end[1, 0]/end[1, 1], 1/end[1, 1]
    initial = np.array([[1., 0.], [rleft, transmission]])/np.sqrt(2*np.pi*SPEED)
    return transfer @ initial, float(abs(rleft)**2), end


def force(energy, other):
    first, _, _ = modes(float(energy))
    second, _, _ = modes(float(other))
    integrand = np.einsum("xai,ab,xbj->xij", first.conj(), SY, second)
    return -(energy+other)*simpson(MASS[:, None, None]/SPEED*integrand, x=X, axis=0)


def vacuum_spectrum(nu, order=20):
    nodes, weights = leggauss(order)
    energies = (nodes+1)*nu/2
    values = [np.linalg.norm(force(e, e-nu))**2 for e in energies]
    return float(np.pi*nu/2*np.dot(weights, values))


def diagnostic():
    e, ep = .31, -.17
    u, _, _ = modes(e)
    other, _, _ = modes(ep)
    direct = simpson(MPRIME[:, None, None]
                     *np.einsum("xai,ab,xbj->xij", u.conj(), SX, other), x=X, axis=0)
    identity_error = float(np.linalg.norm(direct-force(e, ep)))
    assert identity_error < 2e-7
    expected = np.tanh(AREA)**2/(6*np.pi*SPEED**2)
    rows = []
    for nu in [.001, .003, .01, .1, 1., 6.]:
        value = vacuum_spectrum(nu)
        rows.append({"nu": nu, "chi_I": value, "chi_I_over_nu3": value/nu**3})
    assert abs(rows[0]["chi_I_over_nu3"]-expected)/expected < 1e-4
    onsite = force(.41, .41)
    _, reflection, _ = modes(.41)
    flux_expected = 2*.41**2*reflection/(np.pi**2*SPEED**2)
    flux_error = float(abs(np.linalg.norm(onsite)**2-flux_expected))
    assert flux_error < 2e-7
    temperature = .12
    nodes, weights = leggauss(40)
    energies = nodes*12*temperature
    values = []
    for en in energies:
        _, reflect, _ = modes(float(en))
        minus_occupation_derivative = 1/(4*temperature*np.cosh(en/(2*temperature))**2)
        values.append(en**2*reflect*minus_occupation_derivative)
    friction = float(2/(np.pi*SPEED**2)*12*temperature*np.dot(weights, values))
    assert friction > 0
    return {"scope": "static smooth-profile energy scattering; no UV cutoff or nonlinear apparatus simulation",
            "A": AREA, "v": SPEED, "width": WIDTH,
            "exact_force_identity_error": identity_error,
            "ground_low_frequency_coefficient": expected,
            "vacuum_spectrum": rows,
            "onshell_momentum_flux_norm_error": flux_error,
            "T": temperature, "thermal_friction_quadrature": friction}


def paid_parameters():
    area, width, speed, species, band = 8., 1e-18, .5, 4, 1e12
    gradient_l1_bound = (10/3)*speed*area/width
    b4 = np.exp(4*area)/(np.pi*speed)**2
    induced_bound = 16*species*b4*area*gradient_l1_bound/np.sqrt(3)
    b4_two = np.exp(8*area)/(np.pi*speed)**2
    induced_two = 16*species*b4_two*(np.sqrt(2)*area)*(np.sqrt(2)*gradient_l1_bound)/np.sqrt(3)
    error = 16*band*width/speed+6/np.cosh(area)
    assert error < .00406
    return {"A": area, "width": width, "v": speed, "N": species,
            "declared_band_Estar": band, "scattering_amplitude_bound": error,
            "single_layer_mu_upper_bound": float(induced_bound),
            "two_layer_mu_operator_upper_bound": float(induced_two),
            "explicit_paid_bare_mass_per_wall": float(2*induced_two+1),
            "warning": "paid extremely loose finite mass; no prepared packet-tail or full task certificate"}


if __name__ == "__main__":
    print(json.dumps({"Dirac_checks": diagnostic(),
                      "paid_finite_parameters": paid_parameters()}, indent=2))
