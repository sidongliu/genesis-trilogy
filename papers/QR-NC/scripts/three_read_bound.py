"""Uniform analytic bounds for the common nine-bit QR-NC digitizer.

Requires mpmath. No grid, Monte Carlo, or extra readout permission is used.
Prints high-precision evaluations of the conservative inequalities in
Proposition 'Finite-record separation'. The paper supplies their proof.
"""
import json
import math
import mpmath as mp

mp.mp.dps = 100
delta = mp.mpf(1) / 2
r = mp.exp(-2 * mp.pi**2 / delta**2)
geometric = r / (1 - r)
bias = delta / mp.pi * geometric
moment = 1 + delta**2 / 12 + (4 + delta**2 / mp.pi**2) * geometric
phi = mp.exp(-mp.mpf(14)**2 / 2) / mp.sqrt(2 * mp.pi)
# Mills' inequality bounds the actual Gaussian tail from above.
tail_upper = 2 * phi * (14 + mp.mpf(1) / 14)
risk = (mp.sqrt(mp.mpf(11) / 8 * moment + 4 * bias**2)
        + 4 * mp.sqrt(tail_upper))**2
lower_two = 1 / (4 * mp.pi**2 / 20**2 + mp.mpf(2) / 4)
assert r < mp.mpf('6e-35')
assert bias < mp.mpf('1e-35')
assert moment < mp.mpf(49) / 48 + mp.mpf('1e-30')
assert tail_upper < mp.mpf('3.1e-42')
assert risk < mp.mpf('1.404') < mp.mpf('1.6') < lower_two
for q in (mp.mpf(1)/3, -mp.mpf(1)/3):
    assert mp.almosteq(mp.mpf(3)/4 * (q + q) - mp.mpf(1)/2 * 3*q, 0)

# A separate finite-ADC calculation checks the implementation at a few
# source points. This does not replace the uniform analytic proof above.
def adc_moments(mu):
    labels = [-64 + k/2 for k in range(257)]
    cdf = lambda x: (1 + math.erf((x-mu)/math.sqrt(2)))/2
    edges = [0.] + [cdf(x+.25) for x in labels[:-1]] + [1.]
    probs = [edges[k+1]-edges[k] for k in range(257)]
    assert min(probs) >= 0 and abs(math.fsum(probs)-1) < 1e-14
    mean = math.fsum(x*p for x,p in zip(labels, probs))
    variance = math.fsum((x-mean)**2*p for x,p in zip(labels, probs))
    return mean, variance

sample_risks = []
for sign in (-1, 1):
    for theta in (0, 10, 20):
        for alpha in (-30, 0):
            low_mean, low_var = adc_moments(theta + sign*alpha/3)
            high_mean, high_var = adc_moments(theta + sign*alpha)
            mse = 9*low_var/8 + high_var/4 + (1.5*low_mean-.5*high_mean-theta)**2
            assert mse < 1.404
            sample_risks.append(mse)
print(json.dumps({
    'scope': 'uniform analytic upper bound, not a grid maximum',
    'gaussian_fourier_factor': mp.nstr(r, 70),
    'rounding_bias_bound': mp.nstr(bias, 70),
    'rounded_second_moment_bound': mp.nstr(moment, 70),
    'clipping_tail_upper': mp.nstr(tail_upper, 70),
    'three_read_risk_upper': mp.nstr(risk, 70),
    'two_read_risk_lower': mp.nstr(lower_two, 70),
    'separate_ADC_moment_checks': len(sample_risks),
    'largest_sample_unprojected_risk': max(sample_risks),
    'exact_optimal_read_counts': {'null': 1, 'timelike': 3, 'spacelike': 3}
}, indent=2))
