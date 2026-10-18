"""c6: exact small-ball multipole tower and its Fisher spectrum (bridge to C-III Prop. 'Resolution order').
Normalized reading y(R) = dK_B / (2 pi V_d R^{d+1}/(d+2)) = sum_k a_k (R/L)^{2k} theta_k,  theta_k = L^{2k} Lap^k T_uu(x0),
a_k = d(d+2) / (4^k k! (d/2)_k (d+2k)(d+2k+2)).
Supplied readout model: radii uniform on (0, Rmax], n readings per record, i.i.d. Gaussian noise sigma.
Conditional information of direction k (lower directions nuisance) = Schur complement = (Cholesky L_kk)^2.
Closed form (Cauchy matrix): I_k = (n/sigma^2) a_k^2 rho^{4k} (4k+1)^{-1} prod_{j<k} [2(k-j)]^2/[2(k+j)+1]^2, rho=Rmax/L.
Check closed form vs mpmath Cholesky; fit alpha in log I_k = -alpha k log k + O(k)."""
import mpmath as mp
mp.mp.dps = 80

def a(k, d):
    return mp.mpf(d*(d+2))/(4**k*mp.factorial(k)*mp.rf(mp.mpf(d)/2, k)*(d+2*k)*(d+2*k+2))

def closed_I(k, d, rho=mp.mpf(1), n=1, sigma=1):
    p = mp.mpf(1)/(4*k+1)
    for j in range(k):
        p *= mp.mpf(2*(k-j))**2/mp.mpf(2*(k+j)+1)**2
    return n/mp.mpf(sigma)**2*a(k, d)**2*rho**(4*k)*p

def cholesky_I(K, d, rho=mp.mpf(1)):
    F = mp.matrix(K, K)
    for j in range(K):
        for k in range(K):
            F[j, k] = a(j, d)*a(k, d)*rho**(2*j+2*k)/(2*j+2*k+1)   # int_0^1 x^{2j+2k} dx (uniform radius density)
    Lc = mp.cholesky(F)
    return [Lc[k, k]**2 for k in range(K)]

lines = []
for d in (2, 3, 4):
    K = 14
    ch = cholesky_I(K, d)
    for k in range(K):
        c = closed_I(k, d)
        assert abs(ch[k]/c - 1) < mp.mpf('1e-40'), (d, k, ch[k], c)
    lines.append(f"d={d}: closed form = Cholesky Schur complement for k<{K} (rel. err < 1e-40)")
    # alpha fit on large k using closed form
    ks = list(range(20, 201, 20))
    xs = [k*mp.log(k) for k in ks]; ys = [mp.log(closed_I(k, d)) for k in ks]
    # least squares y = -alpha x + beta k + gamma
    import numpy as np
    A = np.array([[float(x), float(k), 1.0] for x, k in zip(xs, ks)])
    coef = np.linalg.lstsq(A, np.array([float(y) for y in ys]), rcond=None)[0]
    lines.append(f"d={d}: fit log I_k = -alpha k log k + beta k + gamma on k=20..200: alpha = {-coef[0]:.4f}, beta = {coef[1]:.3f}")
    lines.append(f"       -log I_k/(k log k) at k=10,100,1000: " + ", ".join(f"{float(-mp.log(closed_I(k, d))/(k*mp.log(k))):.3f}" for k in (10, 100, 1000)))
    # dependence on rho only in the O(k) term
    r2 = mp.mpf(3)
    lines.append(f"       rho=3: change of log I_k at k=100 equals 4k log rho? {float(mp.log(closed_I(100, d, rho=r2))-mp.log(closed_I(100, d))):.4f} vs {float(400*mp.log(r2)):.4f}")
# resolution order: K(N) = max{k: N I_k >= c}, compare with log N/(4 log log N)
d = 3
for logN in (10, 30, 100, 300, 1000):
    N = mp.e**logN
    k = 0
    while N*closed_I(k+1, d) >= 1:
        k += 1
    lines.append(f"resolution order d=3, rho=1, c=1: log N={logN}: K(N)={k};  (L/4)/W(L/4) = {float((mp.mpf(logN)/4)/mp.lambertw(mp.mpf(logN)/4)):.2f}")
print("\n".join(lines))
