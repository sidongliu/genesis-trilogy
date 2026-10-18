#!/usr/bin/env python3
"""Check 3: consensus of speeds through a common mediator (star graph), one-loop Yukawa flows.

Species: fermions a=1..n with speeds v_a, couplings g_a, multiplicities N_a; one real scalar (speed u).
  dv_a/dl = a_a ((v_a + 2u)/3 - v_a) = (2/3) a_a (u - v_a),   a_a = g_a^2 / (4 pi^2 u (u+v_a)^2)
  d(u^2)/dl = sum_a b_a (v_a^2 - u^2),                         b_a = N_a g_a^2 / (4 pi^2 v_a^3)
  dg_a^2/dl = -2 g_a^4/(4 pi^2) [ 1/(v_a u (v_a+u)) + 1/(u (v_a+u)^2) ] - g_a^2 sum_b N_b g_b^2/(4 pi^2 v_b^3)
Claims:
 (a) the spread D = max(u, v_a) - min(u, v_a) obeys D(l) <= D(0) exp(-(2/3) int_0^l min_a a_a dl')  (Theorem);
 (b) max speed non-increasing, min non-decreasing, along every trajectory;
 (c) a species with g_a = 0 keeps its speed: no consensus without connectivity;
 (d) a chain (fermion 1 - scalar - fermion 2 - second scalar - fermion 3) still converges (connectivity, not a star, suffices);
 (e) composite read-out speed of a weakly bound pair: mass-weighted mean of squared speeds (convexity of composites).
Output: check_3_output.txt
"""
import numpy as np
from scipy.integrate import solve_ivp

out = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.append(s)
rng = np.random.default_rng(7)
pi2 = np.pi**2

def make_rhs(Na):
    n = len(Na)
    def rhs(l, y):
        v = y[:n]; u = y[n]; g2 = y[n+1:2*n+1]
        a = g2/(4*pi2*u*(u+v)**2)
        dv = (2/3)*a*(u - v)
        b = Na*g2/(4*pi2*v**3)
        du = np.sum(b*(v**2 - u**2))/(2*u)
        zphi = np.sum(Na*g2/(4*pi2*v**3))
        dg2 = -2*g2**2/(4*pi2)*(1/(v*u*(v+u)) + 1/(u*(v+u)**2)) - g2*zphi
        dI = np.min(a)   # integral of min a_a
        return np.concatenate([dv, [du], dg2, [dI]])
    return rhs

say("== (a)-(b) star graph: contraction bound along random trajectories ==")
worst = -np.inf; mono_ok = True
for trial in range(60):
    n = rng.integers(2, 6)
    Na = rng.integers(1, 4, size=n).astype(float)
    v0 = rng.uniform(0.5, 1.5, size=n); u0 = rng.uniform(0.5, 1.5)
    g20 = rng.uniform(0.5, 30.0, size=n)
    y0 = np.concatenate([v0, [u0], g20, [0.0]])
    L = np.logspace(-2, 6, 300)
    sol = solve_ivp(make_rhs(Na), (0, L[-1]), y0, t_eval=L, rtol=1e-10, atol=1e-13, method='LSODA')
    v = sol.y[:n]; u = sol.y[n]; I = sol.y[-1]
    allsp = np.vstack([v, u[None, :]])
    D = allsp.max(0) - allsp.min(0)
    D0 = max(np.max(v0), u0) - min(np.min(v0), u0)
    ratio = np.max(np.log(D/D0) + (2/3)*I)   # must be <= 0
    worst = max(worst, ratio)
    mono_ok &= np.all(np.diff(allsp.max(0)) <= 1e-10) and np.all(np.diff(allsp.min(0)) >= -1e-10)
say(f"60 random star systems (2-5 fermion species): max over trajectories of ln(D/D0) + (2/3) int min a = {worst:.3e} (must be <= 0)")
say(f"max speed non-increasing and min non-decreasing on all trajectories: {mono_ok}")

# one explicit example
Na = np.array([1.0, 2.0, 1.0]); v0 = np.array([0.8, 1.0, 1.3]); u0 = 1.6; g20 = np.array([3.0, 5.0, 2.0])
L = np.array([0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
sol = solve_ivp(make_rhs(Na), (0, L[-1]), np.concatenate([v0, [u0], g20, [0.0]]), t_eval=L, rtol=1e-11, atol=1e-14, method='LSODA')
for i, l in enumerate(L):
    sp_ = np.concatenate([sol.y[:3, i], [sol.y[3, i]]])
    say(f"  l={l:8.0f}: v = {np.round(sol.y[:3, i], 6)}, u = {sol.y[3, i]:.6f}, spread = {sp_.max()-sp_.min():.3e}")

say("\n== (c) a decoupled species keeps its own cone ==")
g20 = np.array([3.0, 5.0, 0.0])
sol = solve_ivp(make_rhs(Na), (0, 1e6), np.concatenate([v0, [u0], g20, [0.0]]), rtol=1e-11, atol=1e-14, method='LSODA')
say(f"  g_3 = 0: final v = {np.round(sol.y[:3, -1], 6)}, u = {sol.y[3, -1]:.6f}; species 3 stays at {sol.y[2, -1]:.6f} (initial 1.3)")

say("\n== (d) chain: f1 - s1 - f2 - s2 - f3 (f2 couples to both scalars) ==")
def chain_rhs(l, y):
    v1, v2, v3, u1, u2, g1, g2a, g2b, g3 = y
    def fdot(v, u, g2): return (2/3)*g2/(4*pi2*u*(u+v)**2)*(u - v)
    dv1 = fdot(v1, u1, g1)
    dv2 = fdot(v2, u1, g2a) + fdot(v2, u2, g2b)
    dv3 = fdot(v3, u2, g3)
    du1 = (g1/(4*pi2*v1**3)*(v1**2 - u1**2) + g2a/(4*pi2*v2**3)*(v2**2 - u1**2))/(2*u1)
    du2 = (g2b/(4*pi2*v2**3)*(v2**2 - u2**2) + g3/(4*pi2*v3**3)*(v3**2 - u2**2))/(2*u2)
    # couplings: marginal decay, schematic common coefficient (equal-speed values)
    dg = [-(5/(8*pi2))*x**2 for x in (g1, g2a, g2b, g3)]
    return [dv1, dv2, dv3, du1, du2] + dg
y0 = [0.7, 1.0, 1.4, 1.2, 0.9, 6.0, 6.0, 6.0, 6.0]
L = np.array([0, 1e2, 1e4, 1e6, 1e8])
sol = solve_ivp(chain_rhs, (0, L[-1]), y0, t_eval=L, rtol=1e-11, atol=1e-14, method='LSODA')
for i, l in enumerate(L):
    s5 = sol.y[:5, i]
    say(f"  l={l:9.0f}: speeds (f1,f2,f3,s1,s2) = {np.round(s5, 6)}, spread {s5.max()-s5.min():.3e}")

say("\n== (e) composite read-out speed of a weakly bound pair (non-relativistic estimate) ==")
# E0 = m1 c1^2 + m2 c2^2 - B,  m* = m1 + m2 (+O(B/c^2))  =>  c_comp^2 = (m1 c1^2 + m2 c2^2 - B)/(m1+m2)
for (m1, c1, m2, c2) in [(1.0, 1.0, 1.0, 0.8), (1.0, 1.0, 10.0, 0.9), (0.1, 1.2, 2.0, 1.0)]:
    cc2 = (m1*c1**2 + m2*c2**2)/(m1 + m2)
    say(f"  m=({m1},{m2}), c=({c1},{c2}): c_comp (B=0) = {np.sqrt(cc2):.6f}, inside [{min(c1,c2)}, {max(c1,c2)}]: {min(c1,c2) <= np.sqrt(cc2) <= max(c1,c2)}")
say("  (exact lattice check of the composite cone: check_4_qca_cone.py)")

open(__file__.replace("check_3_consensus.py", "check_3_output.txt"), "w").write("\n".join(out) + "\n")
