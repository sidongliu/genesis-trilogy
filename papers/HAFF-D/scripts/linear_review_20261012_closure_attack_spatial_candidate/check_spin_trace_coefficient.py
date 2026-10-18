"""Finite spatial-regulator coefficient, with FULL Gaussian occupation.

Two actual initial tilted-spin histories; same matrix Hamiltonian and fields.
At h=0 the Y sectors are exactly quadratic. Direct covariance differentiation
computes the tested trace's t^2 coefficient without truncating oscillator
occupation. This is not an active-h or coupled-support numerical trajectory.
"""

import json
import numpy as np


def bump(x, radius):
    out = np.zeros_like(x)
    mask = abs(x) < radius
    out[mask] = np.exp(-1/(1-(x[mask]/radius)**2))
    return out


def power(a, exponent):
    value, vector = np.linalg.eigh(a)
    return (vector * value**exponent) @ vector.T


def compute(n, inertia):
    halfwidth = .8
    mu, omega, lam, g, velocity = .3, 1.4, .6, .2, .8
    rx = ry = 1/np.sqrt(2)
    dx = 2*halfwidth/(n+1)
    x = -halfwidth + dx*np.arange(1, n+1)
    lapse2 = 1/np.cos(x)**2
    w = bump(x, .65)
    f = bump(x, .45)
    weight = bump(x, .55)
    grad = (2*np.eye(n)-np.eye(n, k=1)-np.eye(n, k=-1))/dx**2
    clock = grad + np.diag(lapse2*mu**2)
    material = grad + np.diag(lapse2*omega**2)
    zero = np.zeros_like(clock)
    q0 = np.block([[power(clock, -.5)/2, zero],
                   [zero, power(material, -.5)/2]])
    p0 = np.block([[power(clock, .5)/2, zero],
                   [zero, power(material, .5)/2]])
    coherent_p = np.r_[np.sqrt(inertia*dx)*velocity*f, np.zeros(n)]
    chi_variance = np.diag(q0)[:n]/(inertia*dx)
    calibration = lam*g*w*chi_variance/omega**2

    def branch(sign):
        amplitude = lam + sign*g*w
        b00 = mu**2 + amplitude**2/(inertia*omega**2)
        b01 = amplitude/np.sqrt(inertia)
        b11 = np.full(n, omega**2)
        stiffness = np.block([
            [grad+np.diag(lapse2*b00), np.diag(lapse2*b01)],
            [np.diag(lapse2*b01), grad+np.diag(lapse2*b11)],
        ])
        q2_cov = p0-(stiffness@q0+q0@stiffness)/2
        q2 = q2_cov + np.outer(coherent_p, coherent_p)

        def trace_density(q):
            return -(b00*np.diag(q)[:n]+b11*np.diag(q)[n:]
                     +2*b01*np.diag(q[:n, n:]))/dx

        initial_trace = trace_density(q0) + 2*sign*calibration
        trace_coefficient = trace_density(q2)
        return stiffness, initial_trace, trace_coefficient

    kp, initial_p, coeff_p = branch(1)
    km, initial_m, coeff_m = branch(-1)
    initial_contrast = ry*(initial_p-initial_m)
    actual_coefficient = ry*np.sum(weight*lapse2*(coeff_p-coeff_m))*dx
    classical_density = -4*lam*g*ry*velocity**2*w*f*f/omega**2
    classical_coefficient = np.sum(weight*lapse2*classical_density)*dx
    vacuum_correction = actual_coefficient-classical_coefficient
    source_sign_margin = abs(classical_coefficient)/2-abs(vacuum_correction)
    # Independent closed polynomial in 1/I from the exact block covariance.
    # This is an algebraic consistency check, not a smooth-embedding proof.
    qc, qu = np.diag(q0)[:n], np.diag(q0)[n:]
    amplitude_plus, amplitude_minus = lam+g*w, lam-g*w
    delta_a2 = amplitude_plus**2-amplitude_minus**2
    delta_a4 = amplitude_plus**4-amplitude_minus**4
    b1_density = ry*lapse2*delta_a2*(mu**2*qc/omega**2+qc+qu)/dx
    b2_density = ry*lapse2*delta_a4*qc/(omega**4*dx)
    closed_vacuum_correction = np.sum(
        weight*lapse2*(b1_density/inertia+b2_density/inertia**2))*dx
    center = np.argmin(abs(x))
    center_d = -classical_density[center]
    center_I_bound = max(4*abs(b1_density[center])/center_d,
                         np.sqrt(4*abs(b2_density[center])/center_d), 1.)
    # These are local leading scalar-source->Phi->Y coefficients, not a
    # numerical active-h loop. Normalized sensor weighting is explicit.
    rho = w/np.sum(w*dx)
    kappa, sensor_h = .1, .02
    geometry_t4_density = -kappa*lapse2*(ry*(coeff_p-coeff_m))/12
    y_causal_t5_coefficient = 2*sensor_h*rx*np.sum(rho*geometry_t4_density)*dx/5
    return {
        "spatial_cells": n, "I": inertia,
        "initial_trace_contrast_max": float(np.max(abs(initial_contrast))),
        "classical_trace_t2_test_coefficient": float(classical_coefficient),
        "actual_full_occupation_trace_t2_test_coefficient": float(actual_coefficient),
        "vacuum_coefficient_correction": float(vacuum_correction),
        "closed_polynomial_vacuum_correction": float(closed_vacuum_correction),
        "vacuum_closed_form_residual": float(vacuum_correction-closed_vacuum_correction),
        "sufficient_center_I_bound_static_regulator": float(center_I_bound),
        "sign_margin": float(source_sign_margin),
        "calibration_max": float(np.max(calibration)),
        "minimum_stiffness_plus": float(np.linalg.eigvalsh(kp)[0]),
        "minimum_stiffness_minus": float(np.linalg.eigvalsh(km)[0]),
        "clock_coherent_energy": float(inertia*velocity**2*np.sum(f*f)*dx/2),
        "computed_geometry_to_Y_t5_coefficient": float(y_causal_t5_coefficient),
        "geometry_t4_coefficient_nearest_center": float(geometry_t4_density[np.argmin(abs(x))]),
        "scope": "Finite spatial regulator Gaussian covariance coefficient at h=0; no active-h/support/PDE remainder certificate.",
    }


if __name__ == "__main__":
    print(json.dumps({
        "parameters": {"mu": .3, "omega": 1.4, "lambda": .6,
                       "g": .2, "Omega": .8, "halfwidth": .8,
                       "r_x": 1/np.sqrt(2), "r_y": 1/np.sqrt(2),
                       "kappa": .1, "sensor_h_for_coefficient": .02},
        "inertia_scaling": [compute(48, I) for I in (10, 100, 1000, 10000)],
        "resolution_dependence": [compute(n, 1000) for n in (12, 24, 48, 96)],
    }, indent=2))
