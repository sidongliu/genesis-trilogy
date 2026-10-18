#!/usr/bin/env python3
"""Check 5: which speed does a lattice loop transmit?

3+1 lattice Dirac fermion (Wilson term removes doublers) with a modified hopping so that the node speed v
(the read-out speed of the band point) differs from the largest group velocity:
  h(k) = sum_i d_i(k) alpha_i + M(k) beta,  d_i = v sin k_i (1 + 2b cos k_i)/(1 + 2b),  M = m + r sum_i (1 - cos k_i)
A scalar couples through phi psibar psi. Euclidean T=0 polarisation, coefficients of p0^2 and p_x^2:
  c0(m) = int d^3k/(2pi)^3 [ -t/(4E^3) ],   t = 2|d|^2/E^2
  cs(m) = int d^3k/(2pi)^3 (1/2) d^2/dp_x^2 F(k,p)|_0,  F = 2(1 - (M M' - d.d')/(E E'))/(E + E'),  primes at k+p
Claims: c0 = A0 ln(1/m) + B0 + o(1), cs = As ln(1/m) + Bs + o(1), with A0 = -1/(4 pi^2 v^3) and As/A0 = v^2
(the log, which drives the flow, transmits the read-out speed of the node); Bs/B0 != v^2 (the lattice gives a
finite Lorentz-violating matching term, the lattice version of the Collins et al. effect).
Integration: smooth partition of unity; inner ball in spherical coordinates with log-radial Gauss-Legendre;
outer region on a uniform periodic grid (spectrally accurate). Output: check_5_output.txt
"""
import numpy as np
import sympy as sp

out = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.append(s)

v, b, r = 0.8, -0.3, 1.0
kx, ky, kz, p, m = sp.symbols('kx ky kz p m', real=True)
def dvec(x, y, z):
    return [v*sp.sin(q)*(1 + 2*b*sp.cos(q))/(1 + 2*b) for q in (x, y, z)]
def Mf(x, y, z):
    return m + r*((1 - sp.cos(x)) + (1 - sp.cos(y)) + (1 - sp.cos(z)))
d0 = dvec(kx, ky, kz); dp = dvec(kx + p, ky, kz)
M0 = Mf(kx, ky, kz); Mp = Mf(kx + p, ky, kz)
E0 = sp.sqrt(sum(x**2 for x in d0) + M0**2); Ep = sp.sqrt(sum(x**2 for x in dp) + Mp**2)
F = 2*(1 - (M0*Mp - sum(a*c for a, c in zip(d0, dp)))/(E0*Ep))/(E0 + Ep)
F2 = sp.diff(F, p, 2).subs(p, 0)
d2 = sum(x**2 for x in d0)
f0 = -(2*d2/E0**2)/(4*E0**3)
f_s = sp.lambdify((kx, ky, kz, m), F2/2, 'numpy')
f_t = sp.lambdify((kx, ky, kz, m), f0, 'numpy')
Ef = sp.lambdify((kx, ky, kz, m), E0, 'numpy')

# consistency of normalisation at p=0: F(k,0) must equal t/E
Fp0 = sp.lambdify((kx, ky, kz, m), F.subs(p, 0), 'numpy')
tE = sp.lambdify((kx, ky, kz, m), (2*d2/E0**2)/E0, 'numpy')
xs = np.random.default_rng(1).uniform(-np.pi, np.pi, size=(3, 1000))
say(f"normalisation check max|F(k,0) - t/E| = {np.max(np.abs(Fp0(*xs, 0.1) - tE(*xs, 0.1))):.2e}")

def S(x):
    x = np.clip(x, 0, 1)
    with np.errstate(divide='ignore', over='ignore'):
        f = np.where(x > 0, np.exp(-1/np.where(x > 0, x, 1)), 0.0)
        g = np.where(x < 1, np.exp(-1/np.where(x < 1, 1 - x, 1)), 0.0)
    return f/(f + g)
rho1, rho2 = 0.4, 0.9
def chi(rho): return S((rho2 - rho)/(rho2 - rho1))

def inner(fun, mm, nrad=500, nth=40, nph=64):
    smin, smax = np.log(mm*1e-4), np.log(rho2)
    xs_, ws_ = np.polynomial.legendre.leggauss(nrad)
    s = smin + (smax - smin)*(xs_ + 1)/2; ws = ws_*(smax - smin)/2
    ct, wt = np.polynomial.legendre.leggauss(nth)
    ph = 2*np.pi*np.arange(nph)/nph; wph = 2*np.pi/nph
    tot = 0.0
    st = np.sqrt(1 - ct**2)
    for si, wi in zip(s, ws):
        rho = np.exp(si)
        X = rho*np.outer(st, np.cos(ph)); Y = rho*np.outer(st, np.sin(ph)); Z = rho*np.outer(ct, np.ones(nph))
        val = fun(X, Y, Z, mm)
        ang = np.sum(wt[:, None]*val)*wph
        tot += wi*rho**3*chi(rho)*ang
    return tot/(2*np.pi)**3

def outer(fun, mm, n=96):
    g = -np.pi + 2*np.pi*(np.arange(n) + 0.5)/n
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    rho = np.sqrt(X**2 + Y**2 + Z**2)
    w = 1 - chi(rho)
    val = np.zeros_like(X)
    mask = w > 0
    val[mask] = fun(X[mask], Y[mask], Z[mask], mm)
    return np.sum(w*val)*(2*np.pi/n)**3/(2*np.pi)**3

# grid convergence of the outer part
say(f"outer-part convergence (m=1e-3): c0 n=64 {outer(f_t,1e-3,64):.12f}, n=96 {outer(f_t,1e-3,96):.12f}; "
    f"cs n=64 {outer(f_s,1e-3,64):.12f}, n=96 {outer(f_s,1e-3,96):.12f}")
say(f"inner-part convergence (m=1e-3): c0 nrad=300 {inner(f_t,1e-3,300):.12f}, nrad=500 {inner(f_t,1e-3,500):.12f}")

ms = np.array([1e-3, 3e-4, 1e-4, 3e-5, 1e-5])
C0 = []; CS = []
for mm in ms:
    c0 = inner(f_t, mm) + outer(f_t, mm)
    cs = inner(f_s, mm) + outer(f_s, mm)
    C0.append(c0); CS.append(cs)
    say(f"  m={mm:.0e}: c0 = {c0:.10f}, cs = {cs:.10f}, cs/c0 = {cs/c0:.8f}")
C0 = np.array(C0); CS = np.array(CS)
Lg = np.log(1/ms)
A0, B0 = np.polyfit(Lg, C0, 1); As, Bs = np.polyfit(Lg, CS, 1)
say(f"fit c0 = A0 ln(1/m) + B0: A0 = {A0:.8f} (expected -1/(4 pi^2 v^3) = {-1/(4*np.pi**2*v**3):.8f}), B0 = {B0:.6f}")
say(f"fit cs = As ln(1/m) + Bs: As = {As:.8f}, Bs = {Bs:.6f}")
say(f"As/A0 = {As/A0:.6f}   (node read-out speed squared v^2 = {v*v:.6f})")
say(f"Bs/B0 = {Bs/B0:.6f}   (differs from v^2: finite lattice Lorentz violation)")
say(f"finite mismatch in units of the log: (Bs - v^2 B0)/(v^2 A0) = {(Bs - v*v*B0)/(v*v*A0):.4f}")
A0x = -1/(4*np.pi**2*v**3); Asx = v*v*A0x
B0m = C0 - A0x*Lg; Bsm = CS - Asx*Lg
say("with the exact log coefficients: B0(m) = " + " ".join(f"{x:.6f}" for x in B0m) + " ; Bs(m) = " + " ".join(f"{x:.6f}" for x in Bsm))
say(f"limit estimates (smallest m): B0 = {B0m[-1]:.5f}, Bs = {Bsm[-1]:.5f}, Bs - v^2 B0 = {Bsm[-1] - v*v*B0m[-1]:.5f}, in units of v^2 |A0|: {(Bsm[-1] - v*v*B0m[-1])/(v*v*abs(A0x)):.3f}")
# successive-slope check (log coefficient from consecutive m values)
sl0 = np.diff(C0)/np.diff(Lg); sls = np.diff(CS)/np.diff(Lg)
say("successive slopes c0: " + " ".join(f"{x:.7f}" for x in sl0))
say("successive slopes ratio cs/c0: " + " ".join(f"{x:.6f}" for x in sls/sl0))

# largest group velocity of the lattice band (m=0)
g = np.linspace(-np.pi, np.pi, 241)
X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
E = Ef(X, Y, Z, 0.0)
h = g[1] - g[0]
gx, gy, gz = np.gradient(E, h, h, h)
vmax = np.max(np.sqrt(gx**2 + gy**2 + gz**2))
say(f"largest group speed of the lattice band (grid 241^3): {vmax:.4f}; node read-out speed v = {v}")
say("=> the logarithm that drives the speed flow carries the node read-out speed, not the largest group speed")

open(__file__.replace("check_5_lattice_bubble.py", "check_5_output.txt"), "w").write("\n".join(out) + "\n")
