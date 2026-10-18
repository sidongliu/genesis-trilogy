"""c5: (a) exact CHM transfer function: int_{|y|<R} (R^2-|y|^2)/(2R) e^{i p.y} d^d y
         = (R^{d+1}/2) pi^{d/2} (2/(pR))^{d/2+1} J_{d/2+1}(pR)   vs numerical quadrature, d=2,3,4;
      normalized f(z) = Gamma(d/2+2)(2/z)^{d/2+1} J_{d/2+1}(z) = 1 - z^2/(2(d+4)) + ...
   (b) multi-frame reconstruction of a traceless conserved T from leading-order readings of boosted balls:
       design conditioning vs maximal rapidity beta; noise and finite-size bias; optimal beta.
Deterministic seed."""
import numpy as np
from scipy.special import jv, gamma
rng = np.random.default_rng(7)

def what_closed(p, R, d):
    z = p*R
    return 0.5*R**(d+1)*np.pi**(d/2)*(2/z)**(d/2+1)*jv(d/2+1, z)

def what_numeric(p, R, d, n=200):
    # radial integral of spherical average of e^{ipr cos}: (2pi)^{d/2} (pr)^{1-d/2} J_{d/2-1}(pr) r^{d-1}
    x, w = np.polynomial.legendre.leggauss(n)
    r = 0.5*R*(x+1); w = 0.5*R*w
    sph = (2*np.pi)**(d/2)*(p*r)**(1-d/2)*jv(d/2-1, p*r)   # int_{S^{d-1}} e^{i p r n_1} dOmega
    return np.sum(w*(R**2-r**2)/(2*R)*sph*r**(d-1))

lines = []
for d in (2, 3, 4):
    for p, R in ((0.7, 1.0), (3.0, 0.8), (11.0, 0.5)):
        a, b = what_closed(p, R, d), what_numeric(p, R, d)
        lines.append(f"(a) d={d} p={p} R={R}: closed {a:.12e}  numeric {b:.12e}  rel {abs(a-b)/abs(b):.1e}")
    z = 1e-3
    f = gamma(d/2+2)*(2/z)**(d/2+1)*jv(d/2+1, z)
    lines.append(f"(a) d={d}: f(1e-3)-1 = {f-1:.6e}  vs  -z^2/(2(d+4)) = {-z**2/(2*(d+4)):.6e}")

# ---------- (b) reconstruction stability, d=3 (D=4) ----------
d = 3; D = 4
E = np.diag([-1.0, 1, 1, 1])
def boost_u(beta, n):
    n = np.asarray(n, float); n = n/np.linalg.norm(n)
    return np.concatenate([[np.cosh(beta)], np.sinh(beta)*n])
dirs = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1),(1,1,0),(1,0,1),(0,1,1),(1,-1,0),(1,0,-1),(0,1,-1)]
idx = [(i, j) for i in range(D) for j in range(i, D)]
def design(us):
    # unknowns: symmetric T_{mu nu} (10), with tracelessness imposed by elimination later
    X = np.array([[ (u[i]*u[j]*(1 if i == j else 2)) for (i, j) in idx] for u in us])
    return X
# tracelessness: -T00 + T11 + T22 + T33 = 0  -> parametrize T00 = T11+T22+T33
def reduce_traceless(X):
    # columns order idx; T00 col index 0; T11,T22,T33 indices
    c00 = idx.index((0, 0)); cs = [idx.index((k, k)) for k in (1, 2, 3)]
    keep = [c for c in range(len(idx)) if c != c00]
    Xr = X[:, keep].copy()
    for c in cs:
        Xr[:, keep.index(c)] += X[:, c00]
    return Xr, keep
def T_from_params(par, keep):
    T = np.zeros((D, D))
    for v, c in zip(par, keep):
        i, j = idx[c]; T[i, j] = T[j, i] = v
    T[0, 0] = T[1, 1] + T[2, 2] + T[3, 3]
    return T
def random_mode():
    k = np.array([1.0, 0.6, 0.3, -0.2])  # timelike (k^2 = -1 + 0.49 = -0.51), units 1/L
    kl = E @ k
    # random traceless, conserved polarization (lower indices)
    B = []
    for (i, j) in idx:
        Bm = np.zeros((D, D)); Bm[i, j] = Bm[j, i] = 1; B.append(Bm)
    C = [[(k @ Bm)[nu] for Bm in B] for nu in range(D)] + [[np.trace(np.linalg.inv(E) @ Bm) for Bm in B]]
    _, S, Vt = np.linalg.svd(np.array(C)); null = Vt[np.sum(S > 1e-10):]
    c = null.T @ rng.normal(size=null.shape[0])
    T = sum(ci*Bm for ci, Bm in zip(c, B))
    return k, kl, T/np.linalg.norm(T)
def fz(z, d=3):
    z = np.maximum(z, 1e-12)
    return gamma(d/2+2)*(2/z)**(d/2+1)*jv(d/2+1, z)

k, kl, Ttrue = random_mode()
k2 = k @ E @ k
lines.append(f"(b) mode k = {k}, k^2 = {k2:.3f}; |T|_F = 1 (lower indices, traceless, conserved)")
def recon_error(beta, R, sigma, ntrial=200):
    us = [np.array([1.0, 0, 0, 0])] + [boost_u(beta, n) for n in dirs]
    X = design(us); Xr, keep = reduce_traceless(X)
    cond = np.linalg.cond(Xr)
    zs = np.array([np.sqrt(max(k2 + (u @ kl)**2, 0))*R for u in us])
    exact = np.array([u @ Ttrue @ u for u in us])*fz(zs)          # exact normalized readings (real part, x0 at phase 0)
    errs = {'00': [], '0i': [], 'ij': []}
    for _ in range(ntrial):
        y = exact + sigma*rng.normal(size=len(us))
        par = np.linalg.lstsq(Xr, y, rcond=None)[0]
        Th = T_from_params(par, keep)
        Dlt = Th - Ttrue
        errs['00'].append(abs(Dlt[0, 0])); errs['0i'].append(np.linalg.norm(Dlt[0, 1:])); errs['ij'].append(np.linalg.norm(Dlt[1:, 1:]))
    return cond, {kk: np.sqrt(np.mean(np.square(v))) for kk, v in errs.items()}
for R in (0.05, 0.2):
    for sigma in (1e-4, 1e-2):
        best = None
        lines.append(f"(b) R={R} L, sigma={sigma}:")
        for beta in (0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 2.5):
            cond, e = recon_error(beta, R, sigma)
            lines.append(f"     beta={beta:4.2f} cond={cond:9.3e} sinh^2={np.sinh(beta)**2:8.3e}  rms err T00={e['00']:.2e} T0i={e['0i']:.2e} Tij={e['ij']:.2e}")
            if best is None or e['ij'] < best[1]:
                best = (beta, e['ij'])
        lines.append(f"     best beta for spatial stress: {best[0]} (err {best[1]:.2e})")
# conditioning scaling check
betas = np.array([0.01, 0.02, 0.04, 0.08])
conds = []
for b in betas:
    us = [np.array([1.0, 0, 0, 0])] + [boost_u(b, n) for n in dirs]
    Xr, _ = reduce_traceless(design(us)); conds.append(np.linalg.cond(Xr))
slope = np.polyfit(np.log(betas), np.log(conds), 1)[0]
lines.append(f"(b) small-beta conditioning: log-log slope of cond vs beta = {slope:.3f} (expect -2)")
print("\n".join(lines))

# ---------- (c) scaling of the optimal spatial-stress error with sigma and R ----------
def bias_and_noise(beta, R):
    """deterministic: bias error (no noise) and noise amplification factor for spatial stress"""
    us = [np.array([1.0, 0, 0, 0])] + [boost_u(beta, n) for n in dirs]
    Xr, keep = reduce_traceless(design(us))
    zs = np.array([np.sqrt(max(k2 + (u @ kl)**2, 0))*R for u in us])
    exact = np.array([u @ Ttrue @ u for u in us])*fz(zs)
    par = np.linalg.lstsq(Xr, exact, rcond=None)[0]
    bias = np.linalg.norm((T_from_params(par, keep) - Ttrue)[1:, 1:])
    pinv = np.linalg.pinv(Xr)
    # rms noise error of spatial block per unit sigma: propagate identity covariance
    Jm = []
    for col in range(Xr.shape[0]):
        e = np.zeros(Xr.shape[0]); e[col] = 1
        Jm.append((T_from_params(pinv @ e, keep))[1:, 1:].ravel())
    amp = np.sqrt(np.sum(np.square(np.array(Jm))))
    return bias, amp
bgrid = np.linspace(0.05, 3.0, 300)
rows = []
for R in (0.02, 0.05, 0.1, 0.2):
    BA = [bias_and_noise(b, R) for b in bgrid]
    for sigma in (1e-6, 1e-4, 1e-2):
        tot = np.array([np.sqrt(bb**2 + (sigma*aa)**2) for bb, aa in BA])
        i = np.argmin(tot)
        rows.append((R, sigma, bgrid[i], tot[i]))
        lines2 = f"(c) R={R} sigma={sigma:.0e}: beta_opt={bgrid[i]:.3f}  E_min={tot[i]:.3e}"
        print(lines2)
Rs = np.array([r[0] for r in rows]); Ss = np.array([r[1] for r in rows]); Es = np.array([r[3] for r in rows])
A = np.column_stack([np.ones_like(Rs), np.log(Ss), np.log(Rs)])
coef = np.linalg.lstsq(A, np.log(Es), rcond=None)[0]
print(f"(c) fit E_min = C sigma^a R^b : C={np.exp(coef[0]):.3f}, a={coef[1]:.3f}, b={coef[2]:.3f}  (expect a~1/2, b~1 in the bias-noise balanced regime)")
sel = Ss >= 1e-2 - 1e-12
coef2 = np.polyfit(np.log(Rs[sel]), np.log(Es[sel]), 1)
print(f"(c) noise-dominated regime (sigma=1e-2): E_min ~ R^{coef2[0]:.3f}")
sel2 = (Rs < 0.03)
coef3 = np.polyfit(np.log(Ss[sel2]), np.log(Es[sel2]), 1)
print(f"(c) small-R regime (R=0.02): E_min ~ sigma^{coef3[0]:.3f} (sigma=1e-6..1e-2)")
sel3 = Ss <= 1e-6*1.0001
coef4 = np.polyfit(np.log(Rs[sel3]), np.log(Es[sel3]), 1)
print(f"(c) low-noise regime (sigma=1e-6): E_min ~ R^{coef4[0]:.3f} (rest-frame finite-size bias, removable by multi-radius extrapolation)")
# small-beta noise amplification exponents
amps = np.array([bias_and_noise(b, 0.0001)[1] for b in (0.01, 0.02, 0.04)])
print(f"(c) noise amplification into spatial stress vs beta (0.01,0.02,0.04): {amps}; slope {np.polyfit(np.log([0.01,0.02,0.04]), np.log(amps),1)[0]:.3f}")
