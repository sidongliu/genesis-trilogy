"""Exact finite Gaussian lattice checks. Does not import Claude's implementation.

All Fourier transforms are unitary. Output goes to stdout; no source files change.
The full-field information sums count real Gaussian degrees of freedom, not
independent complex observations and not independent spatial block values.
"""
import json
import math
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr


def lattice(L, mu=.01, g=0., gamma=0.):
    h = 2*np.sin(np.pi*np.arange(L)/L)
    s = h[:, None]**2+h[None, :]**2
    a = h[:, None]**4+h[None, :]**4
    return mu+s+g*s*s+gamma*a, (np.ones_like(s), s*s, a)


def weights(L, ell):
    k = 2*np.pi*np.arange(L)/L
    w = np.sum(np.exp(1j*np.arange(ell)[:, None]*k[None, :]), axis=0)
    return np.abs(w[:, None]*w[None, :])**2/ell**6


def fold(a, ell):
    n = a.shape[0]//ell
    return a.reshape(ell, n, ell, n).sum(axis=(0, 2))


def spectrum(K, ell, t=0., bath=None):
    if bath is None:
        V = 1/K
    else:
        V = 1/bath+np.exp(-2*bath*t)*(1/K-1/bath)
    return fold(weights(len(K), ell)*V, ell)


def fisher(K, derivatives, ell, t=0.):
    w = weights(len(K), ell)
    v = fold(w/K, ell)
    scores = np.stack([-fold(w*np.exp(-2*K*t)*d/K**2, ell)/v
                       for d in derivatives])
    return .5*np.einsum('iab,jab->ij', scores, scores)


def chernoff(v0, v1):
    logratio = np.log(v1/v0)
    def value(s):
        # -log integral p0^s p1^(1-s), summed over real eigenmodes.
        return .5*np.sum(np.log1p(s*np.expm1(logratio))-s*logratio)
    opt = minimize_scalar(lambda s: -value(s), bounds=(0., 1.), method='bounded',
                          options={'xatol': 1e-13})
    return float(max(0., -opt.fun)), float(opt.x)


def direct_covariance_check():
    L, ell = 8, 2
    K, _ = lattice(L, .03, .15, .1)
    N, n = L*L, L//ell
    eye = np.eye(N).reshape(N, L, L)
    C = np.stack([np.fft.ifft2(np.fft.fft2(e)/K).real.ravel() for e in eye], axis=1)
    A = np.zeros((n*n, N))
    for i in range(n):
        for j in range(n):
            for a in range(ell):
                for b in range(ell):
                    A[i*n+j, (i*ell+a)*L+j*ell+b] = 1/ell**2
    analytic = spectrum(K, ell)
    W = np.stack([np.fft.fft2(e.reshape(n, n), norm='ortho').ravel()
                  for e in np.eye(n*n)], axis=1)
    fourier_cov = W@(A@C@A.T)@W.conj().T
    return {'absolute_spectral_residual': float(np.max(np.abs(np.diag(fourier_cov)-analytic.ravel()))),
            'offdiagonal_residual': float(np.max(np.abs(fourier_cov-np.diag(np.diag(fourier_cov)))))}


def mc_spectrum_check():
    L, ell, samples = 32, 4, 6000
    K, _ = lattice(L, .02, .15, .1)
    rng = np.random.default_rng(71024)
    n = L//ell
    acc = np.zeros((n, n))
    for start in range(0, samples, 100):
        z = rng.normal(size=(100, L, L))
        x = np.fft.ifft2(np.fft.fft2(z, axes=(-2, -1))/np.sqrt(K), axes=(-2, -1)).real
        y = x.reshape(100, n, ell, n, ell).mean(axis=(2, 4))
        acc += (np.abs(np.fft.fft2(y, norm='ortho', axes=(-2, -1)))**2).sum(axis=0)
    ratio = acc/samples/spectrum(K, ell)
    return {'samples': samples, 'absolute_ratio_mean': float(ratio.mean()),
            'absolute_ratio_min': float(ratio.min()), 'absolute_ratio_max': float(ratio.max())}


def memory_mode(L=64, ell=4, Q=(3, 5), dt=.2):
    K, _ = lattice(L, .1)
    n = L//ell
    ids0, ids1 = Q[0]+n*np.arange(ell), Q[1]+n*np.arange(ell)
    rates = K[np.ix_(ids0, ids1)].ravel()
    z = (weights(L, ell)/K)[np.ix_(ids0, ids1)].ravel()
    v = float(z.sum())
    p = z/z.sum()
    a = np.exp(-rates*dt)
    r1, r2 = float(p@a), float(p@(a*a))
    gain = v*(r2-r1*r1)**2/(1-r1*r1)
    cov = v*np.array([[1., r1, r2], [r1, 1., r1], [r2, r1, 1.]])
    two = float(v-cov[2,:2]@np.linalg.solve(cov[:2,:2], cov[:2,2]))
    one = v*(1-r1*r1)
    a1 = r1*(1-r2)/(1-r1*r1)
    a2 = (r2-r1*r1)/(1-r1*r1)
    bits, clip_sigma = 10, 8.
    R = clip_sigma*math.sqrt(v)
    step = 2*R/(2**bits-1)
    tail = math.sqrt(2*v*(clip_sigma*math.exp(-clip_sigma**2/2)/math.sqrt(2*math.pi)
                         +ndtr(-clip_sigma)))
    eta = step/2+tail
    quantized_upper = two+(abs(a1)+abs(a2))**2*eta**2
    coefficient_error = 2*R*2**-21
    finite_coefficient_upper = two+((abs(a1)+abs(a2))*eta+coefficient_error)**2
    rational_A = 3.
    zA = rational_A/math.sqrt(v)
    etaA = rational_A/(2**bits-1)+math.sqrt(2*v*(zA*math.exp(-zA*zA/2)/math.sqrt(2*math.pi)+ndtr(-zA)))
    arithmetic_error = (2*rational_A+1)*2**-17
    rational_upper = two+((abs(a1)+abs(a2))*etaA+arithmetic_error)**2
    return {'L': L, 'ell': ell, 'Q': Q, 'dt': dt, 'variance': v,
            'r1': r1, 'r2': r2, 'markov_defect': r2-r1*r1,
            'risk_current_only': one, 'risk_two_records': two,
            'risk_gain': gain, 'gain_residual': abs(one-two-gain),
            'relative_gain': gain/one, 'linear_predictor': [a1, a2],
            'finite_memory': {'bits_per_record': bits, 'range': [-R, R],
                              'quantization_rms_bound': eta,
                              'prediction_risk_upper_bound': quantized_upper,
                              'coefficient_fractional_bits': 20,
                              'rounded_coefficient_risk_upper_bound': finite_coefficient_upper,
                              'strict_advantage_over_exact_current_only': quantized_upper < one},
            'finite_rational_arithmetic': {'range': [-rational_A, rational_A],
                       'bits_per_record': bits, 'coefficient_and_output_fractional_bits': 16,
                       'arithmetic_absolute_error_bound': arithmetic_error,
                       'prediction_risk_upper_bound': rational_upper,
                       'strict_advantage': rational_upper < one}}


def selfcalibration():
    mu, lam1, lam2, n1, n2 = .1, 4*math.sin(5*math.pi/64)**2, 2., 64, 64
    r1, r2 = -1/(mu+lam1), -1/(mu+lam2)
    F = .5*n1*np.outer([r1, 2], [r1, 2])+.5*n2*np.outer([r2, 2], [r2, 2])
    efficient = F[0,0]-F[0,1]**2/F[1,1]
    closed = n1*n2/(2*(n1+n2))*(r1-r2)**2
    single = .5*(n1+n2)*np.outer([r1, 2], [r1, 2])
    return {'mu': mu, 'eigenvalues': [lam1, lam2], 'counts': [n1, n2],
            'fisher': F.tolist(), 'single_mode_determinant': float(np.linalg.det(single)),
            'two_mode_determinant': float(np.linalg.det(F)),
            'efficient_mu_information': float(efficient), 'closed_residual': abs(efficient-closed)}


def quantized_pair(v0, v1, bits=8):
    # Fixed source-independent thresholds. 2^bits outcomes include two tails.
    limit = 8*math.sqrt(max(v0, v1))
    edges = np.r_[-np.inf, np.linspace(-limit, limit, 2**bits-1), np.inf]
    p = np.diff(ndtr(edges/math.sqrt(v0)))
    q = np.diff(ndtr(edges/math.sqrt(v1)))
    def ch(s):
        return -np.log(np.sum(p**s*q**(1-s)))
    op = minimize_scalar(lambda s: -ch(s), bounds=(1e-6, 1-1e-6), method='bounded')
    return {'bits': bits, 'chernoff_per_read': float(-op.fun),
            'reads_for_5pct_bound': math.ceil(math.log(10)/(-op.fun))}


def main():
    L = 256
    K, der = lattice(L)
    alternatives = {'mass': lattice(L, .0125)[0],
                    'anisotropic_uv': lattice(L, gamma=1/12)[0],
                    'isotropic_uv': lattice(L, g=.1)[0]}
    rows = []
    previous = None
    for ell in (1, 2, 4, 8, 16, 32):
        F = fisher(K, der, ell)
        eigloss = None if previous is None else float(np.linalg.eigvalsh(previous-F).min())
        previous = F
        row = {'ell': ell, 'records_per_snapshot': (L//ell)**2,
               'fisher_total_diagonal': np.diag(F).tolist(),
               'fisher_per_record_diagonal': (np.diag(F)/(L//ell)**2).tolist(),
               'minimum_information_loss_eigenvalue': eigloss, 'contrasts': {}}
        for name, Ka in alternatives.items():
            C, s = chernoff(spectrum(K, ell), spectrum(Ka, ell))
            snapshots = math.ceil(math.log(10)/C)
            row['contrasts'][name] = {'chernoff_full_snapshot': C,
                                    'optimizing_s': s, 'snapshots_for_5pct_bound': snapshots,
                                    'scalar_records_for_bound': snapshots*(L//ell)**2}
        rows.append(row)
    time_rows = []
    for t in (0., .1, 1., 10., 100.):
        time_rows.append({'time': t, 'fisher_full': np.diag(fisher(K, der, 1, t)).tolist(),
                          'fisher_ell8': np.diag(fisher(K, der, 8, t)).tolist()})
    low, high = (1, 0), (L//2, 0)
    bands = {}
    for name, q in [('low', low), ('high', high)]:
        v0, v1 = 1/K[q], 1/alternatives['anisotropic_uv'][q]
        C, _ = chernoff(np.array([v0]), np.array([v1]))
        bands[name] = {'mode': q, 'variances': [float(v0), float(v1)],
                       'continuous_chernoff_per_real_mode': C,
                       'quantized': quantized_pair(v0, v1)}
    out = {'direct_covariance': direct_covariance_check(), 'monte_carlo': mc_spectrum_check(),
           'spatial_scales': rows, 'history': time_rows, 'spectral_readers': bands,
           'coarse_memory': memory_mode(), 'source_and_gain': selfcalibration()}
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
