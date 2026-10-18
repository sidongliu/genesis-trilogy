"""Claude 2026-10-04 (round 24). IMP-RG model v0 (written at the end of the session; NOT run, NOT reviewed, NOT frozen).
Question: which differences in how a Gaussian lattice field was generated stay readable to an observer that reads l x l block averages?
Precision K(k) = m2 + kh2 + g4 kh2^2 + gam (kh_1^4 + kh_2^4), kh = 2 sin(k/2). m2 relevant; g4 and gam irrelevant (gam anisotropic).
A: gam = 0 (nearest-neighbour Laplacian); B: gam = 1/12 (Laplacian improved to O(k^4)): same continuum limit.
Block-averaged field: independent coarse Fourier modes, variance v(Q) = sum over aliases n of |w(k_n)|^2 / K(k_n), k_n = (Q + 2 pi n)/l, w(k) = prod_mu (1 - e^{i l k_mu})/(1 - e^{i k_mu}).
Fisher information per block read = (1/2) mean_Q (d ln v / d theta)^2.
Chernoff information per block read = max_s (1/2) mean_Q [ s ln v0 + (1-s) ln v1 + ln(s/v0 + (1-s)/v1) ]; n = ln(10)/C reads suffice for a 5% error bound.
To do after it runs: Monte-Carlo check of block_var (mc_check), a band-pass observer to show that a difference erased for low-pass observers can be read by a band-pass one, report, freeze, handoff."""
import numpy as np, json

L = 256
h = 2*np.sin(np.pi*np.arange(L)/L)
H1 = h[:, None]*np.ones((1, L)); H2 = h[None, :]*np.ones((L, 1))
K2 = H1**2 + H2**2; K4 = H1**4 + H2**4


def Kfun(t):
    return t.get('m2', 0.0) + K2 + t.get('g4', 0.0)*K2**2 + t.get('gam', 0.0)*K4


def block_var(K, ell):
    Lf = K.shape[0]; Lc = Lf//ell; kk = 2*np.pi*np.arange(Lf)/Lf
    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.where(np.abs(np.sin(kk/2)) < 1e-12, float(ell), (1 - np.exp(1j*ell*kk))/(1 - np.exp(1j*kk)))
    W2 = np.abs(w)**2
    return ((W2[:, None]*W2[None, :])/K).reshape(ell, Lc, ell, Lc).sum(axis=(0, 2))


def fisher_block(t, name, ell, eps=1e-6):
    p, m = dict(t), dict(t); p[name] = t.get(name, 0.0) + eps; m[name] = t.get(name, 0.0) - eps
    d = (np.log(block_var(Kfun(p), ell)) - np.log(block_var(Kfun(m), ell)))/(2*eps)
    return float(0.5*np.mean(d**2))


def chernoff_block(t0, t1, ell):
    v0, v1 = block_var(Kfun(t0), ell), block_var(Kfun(t1), ell)
    return float(max(0.5*np.mean(s*np.log(v0) + (1 - s)*np.log(v1) + np.log(s/v0 + (1 - s)/v1)) for s in np.linspace(0.01, 0.99, 99)))


def mc_check(Ls=64, ell=4, N=3000, seed=1):
    rng = np.random.default_rng(seed); hh = 2*np.sin(np.pi*np.arange(Ls)/Ls)
    a1 = hh[:, None]*np.ones((1, Ls)); a2 = hh[None, :]*np.ones((Ls, 1)); k2 = a1**2 + a2**2; k4 = a1**4 + a2**4
    K = 0.02 + k2 + 0.15*k2**2 + 0.1*k4; Lc = Ls//ell; acc = np.zeros((Lc, Lc))
    for _ in range(N):
        phi = np.fft.ifft2(np.fft.fft2(rng.standard_normal((Ls, Ls)))/np.sqrt(K)).real
        B = phi.reshape(Lc, ell, Lc, ell).mean(axis=(1, 3)); acc += np.abs(np.fft.fft2(B))**2
    r = (acc/N)/block_var(K, ell)
    return float(r.std()/r.mean()), float(r.min()/r.mean()), float(r.max()/r.mean())


if __name__ == '__main__':
    out = {}; T0 = dict(m2=0.01); ells = [1, 2, 4, 8, 16, 32]
    out['mc_check_relspread_min_max'] = mc_check()
    out['fisher_block'] = {nm: {e: fisher_block(T0, nm, e) for e in ells} for nm in ('m2', 'g4', 'gam')}
    out['slope_2_16'] = {nm: float(np.polyfit(np.log([2, 4, 8, 16]), np.log([out['fisher_block'][nm][e] for e in (2, 4, 8, 16)]), 1)[0]) for nm in out['fisher_block']}
    pairs = {'mass .010 vs .0125': (dict(m2=0.01), dict(m2=0.0125)),
             'micro A vs B': (dict(m2=0.01), dict(m2=0.01, gam=1/12)),
             'g4 0 vs .1': (dict(m2=0.01), dict(m2=0.01, g4=0.1))}
    out['chernoff_block'] = {k: {e: chernoff_block(a, b, e) for e in ells} for k, (a, b) in pairs.items()}
    out['reads_5pct'] = {k: {e: float(np.log(10)/c) for e, c in v.items() if c > 1e-300} for k, v in out['chernoff_block'].items()}
    json.dump(out, open('rg_readability_output.json', 'w'), indent=1, default=float)
    print(out['mc_check_relspread_min_max'], out['slope_2_16'])
    for k, v in out['fisher_block'].items(): print('fisher', k, {e: f"{x:.2e}" for e, x in v.items()})
    for k, v in out['chernoff_block'].items(): print('chernoff', k, {e: f"{x:.2e}" for e, x in v.items()})
