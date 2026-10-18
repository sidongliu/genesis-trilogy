"""c1: exact identity  delta(A - (d-1)V/R) = -(1/2) int_B w tau,  w=(R^2-r^2)/(2R),
for an arbitrary (random rational) polynomial symmetric perturbation h_ij in d=2,3,4.
LHS uses the linearized geodesic-sphere formula
   dA - (d-1)/R dV = (1/2) oint_{S_R} (h_kk - h_nn) dA - (d-1)/(2R) int_{B_R} h_kk dV
(the boundary-displacement terms cancel, checked separately below).
Also checks: series coefficients vs Gray-Vanhecke; Pizzetti series of the CHM kernel.
Deterministic (fixed seed). Exact arithmetic (sympy)."""
import itertools, random
import sympy as sp

random.seed(20261006)

def sphere_moment(alpha):
    # int_{S^{d-1}} n^alpha dOmega
    if any(a % 2 for a in alpha):
        return sp.Integer(0)
    d = len(alpha)
    num = 2*sp.prod([sp.gamma(sp.Rational(a+1, 2)) for a in alpha])
    return sp.simplify(num/sp.gamma(sp.Rational(sum(alpha)+d, 2)))

def integrate_poly(expr, xs, R, kind):
    """kind='sphere': oint_{|x|=R} expr dA ; kind='ball': int_{|x|<R} expr dV"""
    d = len(xs)
    P = sp.Poly(sp.expand(expr), *xs)
    tot = sp.Integer(0)
    for mon, c in P.terms():
        m = sum(mon)
        sm = sphere_moment(mon)
        if sm == 0:
            continue
        if kind == 'sphere':
            tot += c*R**(m+d-1)*sm
        else:
            tot += c*R**(m+d)/(m+d)*sm
    return sp.simplify(tot)

def rand_poly(xs, deg):
    terms = []
    for degs in itertools.product(range(deg+1), repeat=len(xs)):
        if sum(degs) <= deg:
            c = sp.Rational(random.randint(-9, 9), random.randint(1, 5))
            terms.append(c*sp.prod([x**k for x, k in zip(xs, degs)]))
    return sum(terms)

R = sp.symbols('R', positive=True)
results = []
for d in (2, 3, 4):
    deg = 4 if d < 4 else 3
    xs = sp.symbols('x1:%d' % (d+1))
    h = [[None]*d for _ in range(d)]
    for i in range(d):
        for j in range(i, d):
            h[i][j] = h[j][i] = rand_poly(xs, deg)
    trh = sum(h[i][i] for i in range(d))
    r2 = sum(x**2 for x in xs)
    hnn_R2 = sum(xs[i]*xs[j]*h[i][j] for i in range(d) for j in range(d))  # = R^2 h_nn on sphere
    # on the sphere |x|=R:  h_nn = hnn_R2 / R^2 ; integrate hnn_R2 then divide by R^2
    lhs = sp.Rational(1, 2)*(integrate_poly(trh, xs, R, 'sphere') - integrate_poly(hnn_R2, xs, R, 'sphere')/R**2) \
          - sp.Rational(d-1, 2)/R*integrate_poly(trh, xs, R, 'ball')
    tau = sum(sp.diff(h[i][j], xs[i], xs[j]) for i in range(d) for j in range(d)) \
          - sum(sp.diff(trh, x, 2) for x in xs)
    w = (R**2 - r2)/(2*R)
    rhs = -sp.Rational(1, 2)*integrate_poly(sp.expand(w*tau), xs, R, 'ball')
    diff = sp.simplify(lhs - rhs)
    results.append((d, deg, diff))
    print(f"d={d}, poly degree {deg}: LHS-RHS = {diff}")

# --- displacement terms cancel: dA has -(d-1)R^{d-2} oint Phi dOmega, dV has -R^{d-1} oint Phi dOmega
d = sp.symbols('d', positive=True)
dA_phi = -(d-1)*R**(d-2)
dV_phi = -R**(d-1)
print("displacement coefficient in dA-(d-1)/R dV :", sp.simplify(dA_phi - (d-1)/R*dV_phi))

# --- series: CHM kernel moments (Pizzetti) and Gray-Vanhecke cross-check
k = sp.symbols('k', integer=True, nonnegative=True)
Om = sp.symbols('Omega', positive=True)
def chm_coeff(kk, dd):
    # int_B w f  =  sum_k  c_k R^{d+1+2k} Delta^k f(0),  c_k = Omega/(4^k k! (d/2)_k (d+2k)(d+2k+2))
    r = sp.symbols('r', positive=True)
    rad = sp.integrate((R**2-r**2)/(2*R)*r**(dd-1+2*kk), (r, 0, R))
    return sp.simplify(Om*rad/(4**kk*sp.factorial(kk)*sp.rf(sp.Rational(dd, 2), kk))/R**(dd+1+2*kk))
for dd in (2, 3, 4, 5):
    c0 = chm_coeff(0, dd); c1 = chm_coeff(1, dd)
    # fixed-volume deficit from Gray-Vanhecke: -Om R^{d+1} tau/(2d(d+2)) - Om R^{d+3} Lap tau/(4 d(d+2)(d+4))
    gv0 = -Om/(2*dd*(dd+2)); gv1 = -Om/(4*dd*(dd+2)*(dd+4))
    print(f"d={dd}: -(1/2)c0 = {sp.simplify(-c0/2)}  GV0 = {gv0};  -(1/2)c1 = {sp.simplify(-c1/2)}  GV1 = {gv1}")
    assert sp.simplify(-c0/2 - gv0) == 0 and sp.simplify(-c1/2 - gv1) == 0

assert all(r[2] == 0 for r in results)
print("ALL c1 CHECKS PASSED")
