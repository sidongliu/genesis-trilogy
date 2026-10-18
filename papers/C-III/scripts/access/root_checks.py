"""Root's separate likelihood and memory checks, not the reviewer's code.

Deterministic short enumeration only; no old long tables are re-run.
"""
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


def adaptive_leaves(theta, slots):
    # A two-slot cooldown chosen from the last acquired outcome is neutral
    # conditional on history, although its marginal distribution depends on theta.
    p = .5 + .2 * theta
    leaves = [(1., 0., 0, None, 0)]
    for _ in range(slots):
        new = []
        for mass, score, count, last, cooldown in leaves:
            if cooldown:
                new.append((mass, score, count, last, cooldown - 1))
                continue
            for y in (0, 1):
                prob = p if y else 1 - p
                s = .2 / p if y else -.2 / (1 - p)
                new.append((mass * prob, score + s, count + 1,
                            y, 2 if y == 0 else 0))
        leaves = new
    assert abs(sum(v[0] for v in leaves) - 1) < 1e-13
    information = sum(mass * score * score for mass, score, *_ in leaves)
    mean_n = sum(mass * n for mass, _, n, *_ in leaves)
    expected = mean_n * .04 / (p * (1 - p))
    assert abs(information - expected) < 1e-12
    return information, mean_n, abs(information - expected)


def exhaustive_gate(slots, h, r):
    en = F(0)
    for bits in itertools.product((0, 1), repeat=slots - 1):
        state = 1
        count = 1
        mass = F(1)
        for next_state in bits:
            working_prob = 1 - h if state else r
            mass *= working_prob if next_state else 1 - working_prob
            state = next_state
            count += state
        en += mass * count
    q = r / (r + h)
    lam = 1 - h - r
    formula = q * slots + (1 - q) * (1 - lam**slots) / (1 - lam)
    assert en == formula
    return str(en)


out = {
    'adaptive_cases': [dict(theta=t, FI=j, EN=n, residual=res)
                       for t in (-.8, 0., .6)
                       for j, n, res in [adaptive_leaves(t, 8)]],
    'gate_EN_exact': {str(r): exhaustive_gate(8, F(1, 20), r)
                     for r in (F(0), F(1, 10), F(3, 5))}
}
x, weights = leggauss(384)
prior = 15 / 16 * (1 - x*x)**2
f = .04 / ((.5 + .2*x) * (.5 - .2*x))
fbar = float(np.sum(weights * prior * f))
assert abs(fbar - .16386772884586234) < 1e-13
assert F(2, 25) / (10 + F(4, 21) / F(1, 20)) == F(21, 3625)
assert F(2, 25) * F(135, 256) / 12 == F(9, 2560)
out.update(Fbar=fbar, no_repair_floor=.08/(10 + fbar/.05),
           coarse_floor_exact='21/3625', fixed_bit_coefficient='9/2560')

# Conditional-assessment identity in a finite classical ensemble, with a
# nonoptimal decoder (so calibration does not depend on optimal prediction).
joint = np.array([[.24, .16], [.07, .13], [.10, .30]])
states = np.array([[.2, .8], [.5, .5], [.8, .2]])
decoders = np.array([[.35, .65], [.6, .4]])
loss = np.sum(states[:, None, :] *
              np.log(states[:, None, :] / decoders[None, :, :]), axis=2)
assessment = np.sum(joint * loss, axis=0) / np.sum(joint, axis=0)
residuals = np.sum(joint * (loss - assessment), axis=0)
assert np.max(np.abs(residuals)) < 1e-14
out['conditional_calibration_residual'] = float(np.max(np.abs(residuals)))
out['scope'] = 'Own short enumerations and quadrature; not blind review or all-paper proof certification.'
out['tests'] = 'passed'
Path(__file__).with_name('root_output.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out, indent=2))
