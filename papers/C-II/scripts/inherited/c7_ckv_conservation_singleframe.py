"""c7: (a) zeta_B = [(R^2 - t^2 - r^2) d_t - 2 t x^i d_i]/(2R) is a conformal Killing vector of Minkowski R^{1,d},
        zeta^t(t=0) = w = (R^2-r^2)/(2R), surface gravity 1 at the edge (so K_B = 2 pi H_zeta, KMS period 2 pi);
    (b) d_mu(zeta_nu T^{mu nu}) = zeta_nu d_mu T^{mu nu} + (div zeta/(d+1)) T^mu_mu for symmetric T;
    (c) at a point, (zeta_B(x), div zeta_B(x)) over diamonds spans R^{d+2}  =>  slice independence of all modular
        charges forces d_mu T^{mu nu} = 0 and T^mu_mu = 0;
    (d) single-frame blindness: for stationary conserved traceless T, the time-reversed T' (T'_{0i} = -T_{0i}) is
        stationary, conserved, traceless, has identical T_00 (all rest-frame ball data equal) and boosted-ball data
        differ by 4 sinh(beta) cosh(beta) n.T_0 . Exact sympy, d = 3."""
import sympy as sp, itertools, random
random.seed(3)
d = 3
t = sp.symbols('t'); X = sp.symbols('x1:%d' % (d+1)); R = sp.symbols('R', positive=True)
co = (t,) + X
eta = sp.diag(-1, *([1]*d))
r2 = sum(x**2 for x in X)
zeta_up = [ (R**2 - t**2 - r2)/(2*R) ] + [ -2*t*x/(2*R) for x in X ]
zeta_dn = [sum(eta[m, n]*zeta_up[n] for n in range(d+1)) for m in range(d+1)]
div = sum(sp.diff(zeta_up[m], co[m]) for m in range(d+1))
ok = True
for m in range(d+1):
    for n in range(d+1):
        lhs = sp.diff(zeta_dn[n], co[m]) + sp.diff(zeta_dn[m], co[n])
        ok &= sp.simplify(lhs - sp.Rational(2, d+1)*div*eta[m, n]) == 0
print("(a) CKV equation holds:", ok, "; div zeta =", sp.simplify(div))
print("(a) zeta^t at t=0:", sp.simplify(zeta_up[0].subs(t, 0)), "; d_r zeta^t at r=R, t=0 (x1 axis):",
      sp.simplify(sp.diff(zeta_up[0], X[0]).subs({t: 0, X[1]: 0, X[2]: 0, X[0]: R})))
# (b) generic symmetric T (functions)
Tf = [[None]*(d+1) for _ in range(d+1)]
for m in range(d+1):
    for n in range(m, d+1):
        Tf[m][n] = Tf[n][m] = sp.Function(f'T{m}{n}')(*co)
lhs = sum(sp.diff(sum(zeta_dn[n]*Tf[m][n] for n in range(d+1)), co[m]) for m in range(d+1))   # T^{mu nu} with upper indices
trace = sum(eta[m, m]*Tf[m][m] for m in range(d+1))
rhs = sum(zeta_dn[n]*sum(sp.diff(Tf[m][n], co[m]) for m in range(d+1)) for n in range(d+1)) + div/(d+1)*trace
print("(b) divergence identity:", sp.simplify(sp.expand(lhs - rhs)) == 0)
# (c) span at a point: diamonds with centre (t_c, x_c) and radius R_c; translate
pt = {t: sp.Rational(1, 7), X[0]: sp.Rational(1, 5), X[1]: -sp.Rational(1, 3), X[2]: sp.Rational(1, 11)}
rows = []
for _ in range(12):
    tc = sp.Rational(random.randint(-20, 20), 50); xc = [sp.Rational(random.randint(-20, 20), 50) for _ in X]
    Rc = sp.Rational(random.randint(60, 120), 50)
    sub = {t: t - tc, **{X[i]: X[i] - xc[i] for i in range(d)}, R: Rc}
    zz = [sp.simplify(z.subs(sub, simultaneous=True).subs(pt)) for z in zeta_up]
    dv = sp.simplify(div.subs(sub, simultaneous=True).subs(pt))
    rows.append(zz + [dv])
print("(c) rank of {(zeta(x), div zeta(x))} over 12 diamonds:", sp.Matrix(rows).rank(), "(need", d+2, ")")
# (d) single-frame blindness
x, y, z = X
# a stationary, conserved, traceless example: uniform radiation bath plus static divergence-free momentum density
rho = sp.Rational(1)
psi = sp.exp(-(x**2 + y**2 + z**2))/10
j = [sp.diff(psi, y), -sp.diff(psi, x), sp.Integer(0)]     # j = curl(psi z_hat), divergence free
def T_of(sign):
    T = sp.zeros(d+1, d+1)                                  # lower indices T_{mu nu}
    T[0, 0] = rho
    for i in range(d):
        T[0, i+1] = T[i+1, 0] = -sign*j[i]                  # T_{0i} = -T^{0i}; momentum density T^{0i} = sign*j
        T[i+1, i+1] = rho/3
    return T
for sgn in (1, -1):
    T = T_of(sgn)
    Tup = eta*T*eta
    cons = [sp.simplify(sum(sp.diff(Tup[m, n], co[m]) for m in range(d+1))) for n in range(d+1)]
    tr = sp.simplify(sum(eta[m, m]*T[m, m] for m in range(d+1)))
    print(f"(d) sign {sgn:+d}: conservation {cons}, trace {tr}")
beta = sp.symbols('beta', positive=True)
u = sp.Matrix([sp.cosh(beta), sp.sinh(beta), 0, 0])
diff = sp.simplify((u.T*T_of(1)*u)[0] - (u.T*T_of(-1)*u)[0])
print("(d) T_00 equal:", sp.simplify(T_of(1)[0, 0] - T_of(-1)[0, 0]) == 0, "; boosted T_uu difference:", sp.factor(diff))
print("(d) DEC-type check at max |j|: rho - max|j| > 0 :", float(rho) - float(sp.sqrt(sum(c**2 for c in j)).subs({x: 1/sp.sqrt(2), y: 0, z: 0})) > 0)
