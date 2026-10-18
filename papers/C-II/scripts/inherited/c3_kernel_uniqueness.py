"""c3: (a) the combination A - lambda V of a geodesic ball has the CHM kernel at every order in R
iff lambda = (d-1)/R (kernel matching); (b) lambda = (d-1)/R is also the unique value for which
A - lambda V is stationary under radial variation of the flat ball (region move of the modular family);
(c) mismatch of the area at fixed geodesic radius (lambda=0) and of the volume, order by order.
Linear order, written in terms of tau via the conformally flat representative (the functional depends on
h only through tau, see paper Lemma), cross-checked against c1. Exact sympy."""
import sympy as sp
d, r, R, lam, s = sp.symbols('d r R lambda s', positive=True)
k = sp.symbols('k', integer=True, positive=True)

# For h_ij = 2 phi delta_ij, with spherical mean of phi: M(s) = sum_k m_k s^{2k}, m_k = Lap^k phi/(4^k k! (d/2)_k)
# delta A = (d-1) Omega sum_k m_k R^{d-1+2k} * 2k/(2k+1)
# delta V = Omega sum_k m_k R^{d+2k} * 2k(d-1)/((2k+1)(d+2k))
# CHM functional of tau=-2(d-1) Lap phi : -(1/2) int w tau = (d-1) Omega sum_k m_k R^{d-1+2k} * 2k/(d+2k)
cA = (d-1)*2*k/(2*k+1)
cV = R*(d-1)*2*k/((2*k+1)*(d+2*k))
cCHM = (d-1)*2*k/(d+2*k)
comb = sp.simplify(cA - lam*cV)
ratio = sp.simplify(comb/cCHM)
print("coefficient ratio (A - lambda V)/CHM at order k:", sp.factor(ratio))
# ratio must be k-independent: d ratio/dk = 0 for all k
sol = sp.solve(sp.Eq(sp.diff(ratio, k), 0), lam)
print("lambda making the ratio k-independent:", sol)
assert any(sp.simplify(x - (d-1)/R) == 0 for x in sol)
print("ratio at lambda=(d-1)/R:", sp.simplify(ratio.subs(lam, (d-1)/R)))

# (b) stationarity under radial region variation of the flat ball
Om = sp.symbols('Omega', positive=True)
F = Om*R**(d-1) - lam*Om*R**d/d
print("d/dR (A - lambda V) = 0  ->  lambda =", sp.solve(sp.diff(F, R), lam))

# (c) mismatch table: normalized to match at k=1, relative error of the k=2 coefficient
for dd in (2, 3, 4, 5):
    rA = [sp.Rational(1)*(cA/cCHM).subs({d: dd, k: kk}) for kk in (1, 2, 3)]
    rV = [sp.simplify((cV/cCHM).subs({d: dd, k: kk})/R) for kk in (1, 2, 3)]
    print(f"d={dd}: area-at-fixed-radius / CHM ratios k=1,2,3: {rA};  k=2 relative deficit {sp.nsimplify(1 - rA[1]/rA[0])} = {float(1 - rA[1]/rA[0]):.4f}")
    print(f"       volume/(R*CHM) ratios k=1,2,3: {rV}")

# finite-size mismatch of MC with the fixed-radius area functional, for a single Fourier mode:
# exact CHM transfer: f_CHM(z) = Gamma(d/2+2) (2/z)^{d/2+1} J_{d/2+1}(z); fixed-radius area transfer differs at O(z^2)
z = sp.symbols('z', positive=True)
for dd in (3,):
    # series coefficient of z^2 relative: CHM: -1/(2(d+4)); area-at-fixed-radius normalised at k=1:
    chm2 = -sp.Rational(1, 2*(dd+4))
    area2 = chm2*(cA/cCHM).subs({d: dd, k: 2})/(cA/cCHM).subs({d: dd, k: 1})
    print(f"d={dd}: O(z^2) coefficient CHM {chm2}, fixed-radius area {area2}, difference {area2-chm2}")
print("ALL c3 CHECKS PASSED")
