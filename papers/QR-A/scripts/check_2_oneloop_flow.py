#!/usr/bin/env python3
"""Check 2: one-loop speed flows in the 3+1 Yukawa model with two speeds.

Model (Euclidean): N Dirac fermions of speed v, one real scalar of speed u, coupling g phi psibar psi.
Claims checked
 (a) closed forms J0 = pi/(2u(v+u)^2), Js = pi(v+2u)/(2 v u^3 (v+u)^2) of the frequency integrals;
 (b) independent direct evaluation of the fermion self-energy derivative (finite p, spatial momentum
     shell 1<|k|<e, full frequency integral, angular integral done numerically): coefficients of
     -i gamma0 p0 and -i v gamma_z p_z agree with 2 J0/(4 pi^3) and (2u^2/3) Js/(4 pi^3);
     fermion target speed (v+2u)/3;
 (c) boson self-energy from a fermion loop of speed v: log coefficients of p0^2 and p_z^2 have ratio v^2
     (single-speed loop is Lorentzian at that speed) and p0^2 coefficient N/(4 pi^2 v^3);
 (d) the resulting flows agree symbolically with Anber-Donoghue PRD 83 105027 Eq.(18) (N=1);
 (e) Jacobian eigenvalue at u=v=1 is (6N+1)/(24 pi^2); N=1 gives 7/(24 pi^2);
 (f) numerical integration of the full flow (speeds + coupling): |u-v| ~ l^{-(6N+1)/(3(2N+3))};
     common endpoint close to (u0 + 6N v0)/(1+6N);
 (g) classification: irrelevant coupling -> frozen difference; fixed point -> power law; marginal -> power of log;
 (h) scale needed for a given suppression with marginal running.
Output: check_2_output.txt
"""
import numpy as np
from scipy.integrate import quad, solve_ivp, dblquad
import sympy as sp

out = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.append(s)

# (a) closed forms
say("== (a) frequency integrals ==")
def J0num(v, u): return quad(lambda t: t**2 / ((t*t + v*v) * (t*t + u*u)**2), -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13)[0]
def Jsnum(v, u): return quad(lambda t: 1.0 / ((t*t + v*v) * (t*t + u*u)**2), -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13)[0]
def J0(v, u): return np.pi / (2*u*(v+u)**2)
def Js(v, u): return np.pi*(v + 2*u) / (2*v*u**3*(v+u)**2)
md = 0
for v, u in [(1, 1), (1, 1.3), (0.7, 1.0), (1, 0.4), (2.0, 0.5)]:
    md = max(md, abs(J0num(v, u)/J0(v, u) - 1), abs(Jsnum(v, u)/Js(v, u) - 1))
say(f"max relative deviation closed form vs quadrature over 5 (v,u) pairs: {md:.2e}")
for v, u in [(1, 1.3), (0.7, 1.0), (1, 0.4)]:
    w = v * (2*u**2/3) * Js(v, u) / (2*J0(v, u))
    say(f"  v={v}, u={u}: target speed from ratio = {w:.12f}, (v+2u)/3 = {(v+2*u)/3:.12f}")

# (b) direct fermion self-energy derivative with spatial shell 1<|k|<e and full k0 integral
say("\n== (b) direct evaluation of Sigma'(0) on a spatial momentum shell ==")
# Sigma(p) = g^2 int d^4k/(2pi)^4 G(k) D(p-k), G(k) = -i (g0 k0 + v g.k)/(k0^2+v^2k^2), D(q)=1/(q0^2+u^2 q^2)
# coefficient of -i gamma0 p0 :  d/dp0 int  k0 D(p-k)/(k0^2+v^2k^2)
# coefficient of -i v gamma_z p_z : d/dpz int  k_z D(p-k)/(k0^2+v^2k^2)
# tensor-product Gauss-Legendre grid: r in [1,e], c in [-1,1], k0 = r tan(a), a in (-pi/2, pi/2)
xr, wr = np.polynomial.legendre.leggauss(60); R = 1 + (np.e - 1)*(xr + 1)/2; WR = wr*(np.e - 1)/2
xc, wc = np.polynomial.legendre.leggauss(60)
xa, wa = np.polynomial.legendre.leggauss(400); A = xa*np.pi/2; WA = wa*np.pi/2
RR, CC, AA = np.meshgrid(R, xc, A, indexing='ij')
WW = (WR[:, None, None]*wc[None, :, None]*WA[None, None, :])
K0 = RR*np.tan(AA); JAC = RR/np.cos(AA)**2 * 2*np.pi*RR**2   # dk0 * (2 pi r^2 dr dc)
KZ = RR*CC
def grid_int(F):
    return np.sum(F*JAC*WW)/(2*np.pi)**4
def direct_coeffs(v, u, h=1e-4):
    Fv = K0**2 + v*v*RR**2
    def time_part(p0):
        return grid_int(K0/Fv/((p0 - K0)**2 + u*u*RR**2))
    def space_part(pz):
        return grid_int(KZ/Fv/(K0**2 + u*u*(RR**2 - 2*KZ*pz + pz*pz)))
    a_t = (time_part(h) - time_part(-h))/(2*h)
    a_s = (space_part(h) - space_part(-h))/(2*h)
    return a_t, a_s
for v, u in [(1.0, 1.0), (1.0, 1.5), (1.0, 0.6)]:
    a_t, a_s = direct_coeffs(v, u)
    pred_t = 2*J0(v, u) / (4*np.pi**3)
    pred_s = (2*u*u/3) * Js(v, u) / (4*np.pi**3)
    say(f"  v={v}, u={u}: gamma0 coeff {a_t:.8e} (pred {pred_t:.8e}, ratio {a_t/pred_t:.6f}); "
        f"gamma_z coeff/v {a_s:.8e} (pred {pred_s:.8e}, ratio {a_s/pred_s:.6f}); target v*a_s/a_t = {v*a_s/a_t:.6f} vs (v+2u)/3 = {(v+2*u)/3:.6f}")

# (c) boson self-energy from a fermion loop with speed v: log coefficients
say("\n== (c) fermion loop for the scalar: single-speed loop is Lorentzian at speed v ==")
# Pi(p) = 4 g^2 N int (k.(k+p))_v / (kt^2 (k+p)t^2), (a.b)_v = a0 b0 + v^2 a.b, kt^2 = k0^2+v^2 k^2.
# Second derivatives at p=0 in p0 and in pz, spatial shell 1<|k|<e.
def bubble_second(v, which):
    kt2 = K0**2 + v*v*RR**2
    if which == 't':
        N0, N1, N2 = kt2, K0, 0.0
        D0, D1, D2 = kt2, 2*K0, 2.0
    else:
        N0, N1, N2 = kt2, v*v*KZ, 0.0
        D0, D1, D2 = kt2, 2*v*v*KZ, 2*v*v
    sec = (N2*D0*D0 - 2*N1*D1*D0 - N0*D2*D0 + 2*N0*D1*D1)/D0**3
    return 4*grid_int(sec/kt2)/2.0
for v in [1.0, 0.5, 1.7]:
    ct = bubble_second(v, 't'); cs = bubble_second(v, 's')
    say(f"  v={v}: Pi coefficient of p0^2 = {ct:.8e} (expected -1/(4 pi^2 v^3) = {-1/(4*np.pi**2*v**3):.8e}); "
        f"ratio pz^2/p0^2 = {cs/ct:.8f} (v^2 = {v*v:.8f})")
say("  (Gamma_phi = p0^2+u^2 p^2 - Pi: the loop adds +N g^2 L/(4 pi^2 v^3) (p0^2 + v^2 p^2))")

# (d) symbolic comparison with Anber-Donoghue Eq. (18)
say("\n== (d) comparison with Anber-Donoghue Eq.(18) ==")
g, cf, cb, N = sp.symbols('g c_f c_b N', positive=True)
# mine (IR flow, l = ln(Lambda/mu)): dv/dl, du/dl ; AD beta = mu d/dmu = -d/dl
dv_mine = g**2*(cb - cf)/(6*sp.pi**2*cb*(cb + cf)**2)
du_mine = N*g**2*(cf**2 - cb**2)/(8*sp.pi**2*cf**3*cb)
beta_cb_AD = g**2*(cb**2 - cf**2)/(8*sp.pi**2*cb*cf**3)
beta_cf_AD = g**2*(cf - cb)/(6*sp.pi**2*cb*(cf + cb)**2)
say("  dv/dl + beta_AD(c_f) =", sp.simplify(dv_mine + beta_cf_AD))
say("  du/dl + beta_AD(c_b) at N=1 =", sp.simplify(du_mine.subs(N, 1) + beta_cb_AD))
beta_g_mine = g**3/(4*sp.pi**2)*(1/(cf*cb*(cf + cb)) + N/(2*cf**3) + 1/(cb*(cf + cb)**2))
beta_g_AD = g**3*(3*cb*cf**2 + 2*cb**2*cf + cb**3 + 4*cf**3)/(8*sp.pi**2*cb*cf**3*(cf + cb)**2)
say("  beta_g(mine, N=1) - beta_g(AD) =", sp.simplify(beta_g_mine.subs(N, 1) - beta_g_AD))
say("  beta_g(mine) at c_f=c_b=1:", sp.simplify(beta_g_mine.subs({cf: 1, cb: 1})), " (expected (2N+3) g^3/(16 pi^2))")

# (e) Jacobian at u=v=1
say("\n== (e) linearised rate ==")
J = sp.Matrix([[sp.diff(dv_mine, cf), sp.diff(dv_mine, cb)], [sp.diff(du_mine, cf), sp.diff(du_mine, cb)]]).subs({cf: 1, cb: 1})
ev = [sp.simplify(e) for e in J.eigenvals()]
say("  eigenvalues of d(v,u)/dl Jacobian at u=v=1:", ev, " -> expected 0 and -(6N+1) g^2/(24 pi^2)")
say("  N=1:", [sp.nsimplify(e.subs(N, 1)) for e in ev])
lvec = sp.Matrix([[1, 6*N]])  # left null vector -> conserved combination u + 6N v  (order (v,u): 6N*v + u)
say("  left null vector check (6N, 1).J =", sp.simplify(sp.Matrix([[6*N, 1]]) * J))

# (f) numerical flows
say("\n== (f) numerical integration of the full one-loop flow ==")
def rhs(l, y, Nf):
    v, u, g2 = y
    dv = g2*(u - v)/(6*np.pi**2*u*(u + v)**2)
    du = Nf*g2*(v*v - u*u)/(8*np.pi**2*v**3*u)
    dg2 = -2*g2**2/(4*np.pi**2)*(1/(v*u*(v + u)) + Nf/(2*v**3) + 1/(u*(v + u)**2))
    return [dv, du, dg2]
for Nf in [1, 4]:
    for (v0, u0, g20) in [(1.0, 1.3, 4.0), (1.0, 0.7, 4.0), (1.0, 1.3, 40.0)]:
        L = np.logspace(0, 9, 400)
        sol = solve_ivp(rhs, (0, L[-1]), [v0, u0, g20], t_eval=L, args=(Nf,), rtol=1e-11, atol=1e-14, method='LSODA')
        v, u, g2 = sol.y
        d = np.abs(u - v)
        sl = np.polyfit(np.log(L[-100:]), np.log(d[-100:]), 1)[0]
        pred = -(6*Nf + 1)/(3*(2*Nf + 3))
        cstar_lin = (u0 + 6*Nf*v0)/(1 + 6*Nf)
        say(f"  N={Nf}, v0={v0}, u0={u0}, g0^2={g20}: |u-v| at l=1e9: {d[-1]:.3e}; log-log slope {sl:.4f} (pred {pred:.4f}); "
            f"common speed {0.5*(u[-1]+v[-1]):.6f} vs linear estimate (u0+6N v0)/(1+6N) = {cstar_lin:.6f}")
        # max/min monotone
        mx = np.maximum(u, v); mn = np.minimum(u, v)
        say(f"     max speed non-increasing: {np.all(np.diff(mx) <= 1e-12)}, min non-decreasing: {np.all(np.diff(mn) >= -1e-12)}, ordering preserved: {np.all(np.sign(u-v) == np.sign(u0-v0))}")

# (g) classification of the coupling history
say("\n== (g) coupling history decides equalisation ==")
def run_hist(g2fun, lmax=200.0, Nf=1, v0=1.0, u0=1.3):
    f = lambda l, y: [g2fun(l)*(y[1]-y[0])/(6*np.pi**2*y[1]*(y[1]+y[0])**2),
                      Nf*g2fun(l)*(y[0]**2-y[1]**2)/(8*np.pi**2*y[0]**3*y[1])]
    s = solve_ivp(f, (0, lmax), [v0, u0], rtol=1e-11, atol=1e-14, dense_output=True)
    return s
s_irr = run_hist(lambda l: 4.0*np.exp(-l))
say(f"  irrelevant (g^2 = 4 e^-l): |u-v| at l=200: {abs(s_irr.y[1,-1]-s_irr.y[0,-1]):.6f} (frozen, initial 0.3)")
gstar = 4.0
s_fp = run_hist(lambda l: gstar)
lam = 7*gstar/(24*np.pi**2)
ls = np.array([50.0, 100.0, 150.0])
d_fp = np.abs(s_fp.sol(ls)[1] - s_fp.sol(ls)[0])
cst = 0.5*(s_fp.sol(150.0)[0] + s_fp.sol(150.0)[1])
say(f"  fixed point g^2 = {gstar}: |u-v| at l=50,100,150: {d_fp}; decay rate fitted {-np.polyfit(ls, np.log(d_fp), 1)[0]:.5f} vs 7 g*^2/(24 pi^2 c*^3) = {lam/cst**3:.5f} (c* = {cst:.5f})")
say("  -> power law (E/Lambda)^{7 g*^2/(24 pi^2)} at a fixed point; power of log for marginal running; frozen for irrelevant.")

# (h) how much running is needed (marginal, N fermions, from g0^2 at Lambda)
say("\n== (h) running needed for a given suppression (marginal Yukawa, near-equal speeds) ==")
for Nf in [1, 10, 100]:
    p = (6*Nf + 1)/(3*(2*Nf + 3)); b = (2*Nf + 3)/(8*np.pi**2)
    for g20 in [1.0, 4*np.pi]:
        for target in [1e-2, 1e-13]:
            # delta/delta0 = (1 + b g0^2 l)^(-p)  =>  l = (target^(-1/p) - 1)/(b g0^2)
            l = (target**(-1/p) - 1)/(b*g20)
            say(f"  N={Nf}, g0^2={g20:.3f}: exponent p={p:.4f}; delta/delta0={target:.0e} needs ln(Lambda/E) = {l:.3e}")
say(f"  compare ln(M_Planck/m_e) = {np.log(1.22e19/0.511e-3):.1f}")

open(__file__.replace("check_2_oneloop_flow.py", "check_2_output.txt"), "w").write("\n".join(out) + "\n")
