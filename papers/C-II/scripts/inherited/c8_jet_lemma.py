"""c8: jet lemma. Any rotation-invariant linear functional of the linearized curvature on a ball depends on h only
through the spherical moments of tau = d_i d_j h_ij - Lap h_kk, i.e. through Lap^k tau(x0).
Test with a functional that is NOT written through tau: Phi_m[h] = int_{B_1} r^{2m} Ric_nn d^3y (radial-radial
linearized Ricci of the d=3 slice), and Psi[h] = oint_{S_1} (Ric_nn - Ric_kk/3) dA (traceless radial Ricci).
Prediction: Phi_m[h] = sum_k mu_{m,k} Lap^k tau(0) with h-independent mu; Psi likewise. Fit mu on random h, test on fresh h.
Exact sympy, d=3, random polynomial h of degree 6."""
import itertools, random
import sympy as sp
random.seed(11)
d = 3
X = sp.symbols('x1:4'); r2 = sum(x**2 for x in X)

def sphere_moment(alpha):
    if any(a % 2 for a in alpha): return sp.Integer(0)
    return 2*sp.prod([sp.gamma(sp.Rational(a+1, 2)) for a in alpha])/sp.gamma(sp.Rational(sum(alpha)+d, 2))
def integ(expr, kind):
    P = sp.Poly(sp.expand(expr), *X); tot = 0
    for mon, c in P.terms():
        m = sum(mon); sm = sphere_moment(mon)
        if sm == 0: continue
        tot += c*sm*(1 if kind == 'sphere' else sp.Rational(1, m+d))
    return sp.nsimplify(tot)
def rand_h(deg=6):
    def rp():
        return sum(sp.Rational(random.randint(-9, 9), random.randint(1, 4))*sp.prod([x**k for x, k in zip(X, ks)])
                   for ks in itertools.product(range(deg+1), repeat=3) if sum(ks) <= deg)
    h = [[None]*3 for _ in range(3)]
    for i in range(3):
        for j in range(i, 3):
            h[i][j] = h[j][i] = rp()
    return h
def lin_ricci(h):
    tr = sum(h[k][k] for k in range(3))
    Ric = [[sp.Rational(1, 2)*sum(sp.diff(h[k][i], X[k], X[j]) + sp.diff(h[k][j], X[k], X[i]) for k in range(3))
            - sp.Rational(1, 2)*sum(sp.diff(h[i][j], x, 2) for x in X) - sp.Rational(1, 2)*sp.diff(tr, X[i], X[j])
            for j in range(3)] for i in range(3)]
    tau = sum(Ric[k][k] for k in range(3))
    return Ric, sp.expand(tau)
def lap(f): return sum(sp.diff(f, x, 2) for x in X)
def data(h, m):
    Ric, tau = lin_ricci(h)
    Rnn_r2 = sp.expand(sum(X[i]*X[j]*Ric[i][j] for i in range(3) for j in range(3)))   # r^2 Ric_nn
    Phi = integ(r2**(m-1)*Rnn_r2, 'ball') if m >= 1 else None
    Psi = integ(Rnn_r2 - sp.Rational(1, 3)*r2*tau, 'sphere')   # on unit sphere r^2=1
    jets = []; f = tau
    for k in range(3):
        jets.append(f.subs({x: 0 for x in X})); f = sp.expand(lap(f))
    # check tau formula consistency
    tau2 = sum(sp.diff(h[i][j], X[i], X[j]) for i in range(3) for j in range(3)) - lap(sum(h[k][k] for k in range(3)))
    assert sp.expand(tau - tau2) == 0
    return Phi, Psi, jets
hs = [rand_h() for _ in range(5)]
D = [data(h, 1) for h in hs]
mu = sp.symbols('mu0:3'); nu = sp.symbols('nu0:3')
solPhi = sp.solve([sp.Eq(D[i][0], sum(mu[k]*D[i][2][k] for k in range(3))) for i in range(3)], mu)
solPsi = sp.solve([sp.Eq(D[i][1], sum(nu[k]*D[i][2][k] for k in range(3))) for i in range(3)], nu)
print("fitted Phi_1 coefficients:", solPhi)
print("fitted Psi coefficients:", solPsi)
for i in (3, 4):
    pPhi = sum(solPhi[mu[k]]*D[i][2][k] for k in range(3)); pPsi = sum(solPsi[nu[k]]*D[i][2][k] for k in range(3))
    print(f"fresh h #{i}: Phi_1 - prediction = {sp.simplify(D[i][0]-pPhi)},  Psi - prediction = {sp.simplify(D[i][1]-pPsi)}")
# analytic expectation for Psi: oint (Ric_nn - tau/3): spherical average of n^i n^j Ric_ij - tau/3; leading jet: zero at k=0
