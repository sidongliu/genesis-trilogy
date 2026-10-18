"""Exact quadratic continuum-mode diagnostic, not an arbitrary-controller proof.

Two local scalar fields, all FFT spatial modes in each reported grid. Because
the actual state is a coherent displacement of its interacting vacuum, the
unchanged vacuum source cancels identically from actual/target differences.
Thus classical mean-field stress is the exact quantum-source difference.
The compact initial profile has no causal contact with the periodic boundary
within the reported window. Grid refinement is diagnostic, not the continuum
proof; the full-mode energy proof is in EXACT_SPATIAL_GAUSSIAN.md.
"""

import json
import numpy as np


def bump(x, radius=2.0):
    y = x / radius
    result = np.zeros_like(x)
    inside = np.abs(y) < 1.0
    result[inside] = np.exp(-1.0 / (1.0 - y[inside] ** 2))
    return result


def run(n, inertia, t):
    length = 40.0
    mu, omega, lam, velocity = 0.3, 1.4, 0.6, 0.8
    x = np.arange(n) * length / n - length / 2
    dx = length / n
    k = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    f = bump(x)
    test = bump(x, radius=3.0)
    flux_test = x * test
    fhat = np.fft.fft(f)

    mass = np.array([[mu**2 + lam**2 / (inertia * omega**2),
                      lam / np.sqrt(inertia)],
                     [lam / np.sqrt(inertia), omega**2]])
    eig, rotation = np.linalg.eigh(mass)
    freq = np.sqrt(k[:, None] ** 2 + eig[None, :])
    sinprop = np.sin(freq * t) / freq
    cosprop = np.cos(freq * t)
    chi_hat = velocity * fhat * (sinprop @ (rotation[0] ** 2))
    chi_dot_hat = velocity * fhat * (cosprop @ (rotation[0] ** 2))
    u_hat = (np.sqrt(inertia) * velocity * fhat
             * (sinprop @ (rotation[1] * rotation[0])))
    u_dot_hat = (np.sqrt(inertia) * velocity * fhat
                 * (cosprop @ (rotation[1] * rotation[0])))

    a, b = np.sqrt(k*k + mu**2), np.sqrt(k*k + omega**2)
    delta = omega**2 - mu**2
    sa, sb = np.sin(a*t)/a, np.sin(b*t)/b
    ca, cb = np.cos(a*t), np.cos(b*t)
    c_hat, c_dot_hat = velocity*fhat*sa, velocity*fhat*ca
    u0_hat = -lam*velocity*fhat*(sa-sb)/delta
    u0_dot_hat = -lam*velocity*fhat*(ca-cb)/delta
    ds = (a*t*np.cos(a*t)-np.sin(a*t))/(2*a**3)
    dcos = -t*np.sin(a*t)/(2*a)
    coefficient = 1/omega**2 - 1/delta
    eta_hat = lam**2*velocity*fhat*(coefficient*ds+(sb-sa)/delta**2)
    eta_dot_hat = lam**2*velocity*fhat*(coefficient*dcos+(cb-ca)/delta**2)

    def fields(qhat, phat):
        return tuple(np.fft.ifft(y).real for y in (qhat, phat, 1j*k*qhat))

    chi, dc, xc = fields(chi_hat, chi_dot_hat)
    u, du, xu = fields(u_hat, u_dot_hat)
    c, cdot, cx = fields(c_hat, c_dot_hat)
    u0, u0dot, u0x = fields(u0_hat, u0_dot_hat)
    eta, etadot, etax = fields(eta_hat, eta_dot_hat)

    contact = lam*chi*u + lam**2*chi**2/(2*omega**2)
    actual_tt = (inertia*(dc**2+xc**2+mu**2*chi**2)/2
                 +(du**2+xu**2+omega**2*u**2)/2+contact)
    actual_xx = (inertia*(dc**2+xc**2-mu**2*chi**2)/2
                 +(du**2+xu**2-omega**2*u**2)/2-contact)
    actual_tx = inertia*dc*xc + du*xu
    base_tt = inertia*(cdot**2+cx**2+mu**2*c**2)/2
    base_xx = inertia*(cdot**2+cx**2-mu**2*c**2)/2
    base_tx = inertia*cdot*cx
    contact0 = lam*c*u0 + lam**2*c**2/(2*omega**2)
    target_tt = (base_tt + cdot*etadot+cx*etax+mu**2*c*eta
                 +(u0dot**2+u0x**2+omega**2*u0**2)/2+contact0)
    target_xx = (base_xx + cdot*etadot+cx*etax-mu**2*c*eta
                 +(u0dot**2+u0x**2-omega**2*u0**2)/2-contact0)
    target_tx = base_tx + cdot*etax+etadot*cx + u0dot*u0x
    initial_energy = inertia*velocity**2*np.sum(f*f)*dx/2
    clock_debit = np.sum(inertia*(dc**2+xc**2+mu**2*chi**2)/2-base_tt)*dx
    clock_debit_target = np.sum(cdot*etadot+cx*etax+mu**2*c*eta)*dx
    pressure_coefficient = -lam**2*velocity**2*np.sum(test*f*f)*dx/omega**2
    return {
        "n": n, "I": inertia, "t": t,
        "minimum_mass_squared": float(eig[0]),
        "energy_relative_error": float(abs(np.sum(actual_tt)*dx-initial_energy)/initial_energy),
        "chi_l2_error": float(np.sqrt(np.sum((chi-c)**2)*dx)),
        "u_l2_error": float(np.sqrt(np.sum((u-u0)**2)*dx)),
        "source_test_errors": {
            name: float(np.sum(weight*(actual-target))*dx)
            for name, actual, target, weight in (
                ("tt", actual_tt, target_tt, test),
                ("xx", actual_xx, target_xx, test),
                ("tx", actual_tx, target_tx, flux_test),
            )
        },
        "clock_energy_debit": float(clock_debit),
        "clock_energy_debit_target": float(clock_debit_target),
        "pressure_response": float(np.sum(test*(actual_xx-base_xx))*dx),
        "momentum_response_odd_test": float(np.sum(flux_test*(actual_tx-base_tx))*dx),
        "pressure_response_over_t_squared": float(np.sum(test*(actual_xx-base_xx))*dx/t**2),
        "pressure_small_time_coefficient": float(pressure_coefficient),
    }


if __name__ == "__main__":
    result = {
        "parameters": {"mu": .3, "omega": 1.4, "lambda": .6, "Omega": .8,
                       "box_length": 40, "profile_radius": 2, "test_radius": 3},
        "inertia_scaling": [run(2048, I, 1.3) for I in (100, 1000, 10000, 100000)],
        "spatial_refinement": [run(n, 1000, 1.3) for n in (512, 1024, 2048, 4096)],
        "pressure_small_time": [run(2048, 10000, t) for t in (.2, .1, .05, .025)],
        "scope": "Exact interacting-coherent quantum source difference; continuum energy proof separate. No arbitrary controller or next-record proof.",
    }
    print(json.dumps(result, indent=2))
