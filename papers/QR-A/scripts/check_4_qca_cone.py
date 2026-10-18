#!/usr/bin/env python3
"""Check 4: the causal polytope of an interacting automaton is common and unrenormalised;
bound-state (composite) group velocities lie inside it; the composite has its own read-out cone.

Model: two distinguishable split-step walkers on Z (species A coin theta_A, species B coin theta_B),
step U = V (W_A x W_B), V = exp(i phi [x1 == x2]) an on-site two-body phase (number conserving, strictly local).
 (a) position-space simulation: after n steps the support lies in supp(psi_0) + n{-1,1}^2 exactly, with interaction;
 (b) total-momentum fibres U_K: bound-state band omega_b(K); max |d omega_b / dK| <= 1 (support speed);
 (c) composite read-out speed c_comp^2 = omega_b(0) omega_b''(0) compared with the constituents' c_eff^2 = theta cot theta
     and with the mass-weighted estimate (theta_A + theta_B - B)/(tan theta_A + tan theta_B).
Output: check_4_output.txt
"""
import numpy as np

out = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.append(s)

sy = np.array([[0, -1j], [1j, 0]])
def Rm(th): return np.cos(th)*np.eye(2) - 1j*np.sin(th)*sy
def Wsym(k, th): return np.diag([np.exp(-1j*k), np.exp(1j*k)]) @ Rm(th)

thA, thB, phi = 0.30, 0.50, 0.40

# (a) position space, ring of L sites
say("== (a) strict causal cone with interaction ==")
L = 41; n = 12
psi = np.zeros((L, L, 2, 2), complex)
x10, x20 = 20, 22
psi[x10, x20] = np.array([[1, 1j], [0.5, -0.3]]); psi /= np.linalg.norm(psi)
CA, CB = Rm(thA), Rm(thB)
for step in range(n):
    psi = np.einsum('ab,xyb d->xya d'.replace(' ', ''), CA, psi)
    psi = np.einsum('cd,xyad->xyac', CB, psi)
    # conditional shift: coin 0 moves +1, coin 1 moves -1 (W(k)=diag(e^{-ik},e^{ik}) R)
    new = np.zeros_like(psi)
    for a, s1 in ((0, 1), (1, -1)):
        for b, s2 in ((0, 1), (1, -1)):
            new[:, :, a, b] = np.roll(np.roll(psi[:, :, a, b], s1, axis=0), s2, axis=1)
    psi = new
    for x in range(L):
        psi[x, x] *= np.exp(1j*phi)
X1, X2 = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')
outside = (np.abs(X1 - x10) > n) | (np.abs(X2 - x20) > n)
w_out = np.sum(np.abs(psi[outside])**2)
say(f"  after {n} steps: weight outside the product cone = {w_out:.3e}; total norm = {np.sum(abs(psi)**2):.15f}")
cm = (X1 + X2)/2
say(f"  centre-of-mass support: max |X - X0| = {np.max(np.abs(cm - (x10+x20)/2)[np.sum(abs(psi)**2, axis=(2,3)) > 1e-30]):.1f} (<= n = {n})")

# (b) fibres
say("\n== (b) bound-state band in total-momentum fibres ==")
Lr = 160
qs = 2*np.pi*np.arange(Lr)/Lr
rs = np.arange(Lr); rs = np.where(rs < Lr//2, rs, rs - Lr)
F = np.exp(-1j*np.outer(qs, rs))/np.sqrt(Lr)          # (F phi)(q)
def UK(K):
    D = np.zeros((Lr, 4, 4), complex)
    for i, q in enumerate(qs):
        D[i] = np.kron(Wsym(q, thA), Wsym(K - q, thB))
    # operator on phi(r) x C^4: F^dag D F, then V
    M = np.einsum('qr,qab,qs->rasb', F.conj(), D, F).reshape(4*Lr, 4*Lr)
    v = np.ones(4*Lr, complex); v[np.repeat(rs == 0, 4)] = np.exp(1j*phi)
    return v[:, None]*M
def bound_state(K, guess=None):
    U = UK(K)
    ev, vec = np.linalg.eig(U)
    w = -np.angle(ev)                                   # quasi-energy omega, e^{-i omega}
    loc = np.sum(np.abs(vec.reshape(Lr, 4, -1)[np.abs(rs) <= 6])**2, axis=(0, 1))
    cand = np.where(loc > 0.6)[0]
    # positive-energy bound state below the (+,+) continuum
    cand = [c for c in cand if 0 < w[c] < thA + thB + 0.2]
    if not cand:
        return np.nan, 0
    c = min(cand, key=lambda c: w[c]) if guess is None else min(cand, key=lambda c: abs(w[c]-guess))
    return w[c], loc[c]
w0, l0 = bound_state(0.0)
cont_min = thA + thB
say(f"  K=0: bound-state quasi-energy {w0:.10f}, localisation weight (|r|<=6) {l0:.4f}; (+,+) continuum starts at {cont_min:.4f}; binding B = {cont_min - w0:.6f}")
Ks = np.linspace(-np.pi, np.pi, 121)
wb = []
g = w0
for K in np.concatenate([Ks[60:], Ks[:60][::-1]]):
    pass
wb = {}
g = w0
for K in Ks[60:]:
    val, _ = bound_state(K, g); wb[K] = val; g = val if not np.isnan(val) else g
g = w0
for K in Ks[:60][::-1]:
    val, _ = bound_state(K, g); wb[K] = val; g = val if not np.isnan(val) else g
Kv = np.array(sorted(wb)); Wv = np.array([wb[k] for k in Kv])
ok = ~np.isnan(Wv)
vg = np.gradient(Wv[ok], Kv[ok])
say(f"  bound band found on {ok.sum()}/{len(Kv)} K points, K in [{Kv[ok].min():.3f}, {Kv[ok].max():.3f}] (merges with continuum outside); max |group velocity| = {np.max(np.abs(vg)):.4f} (support speed 1)")

# (c) composite read-out speed
h = 0.02
wp, _ = bound_state(h, w0); wm, _ = bound_state(-h, w0)
w2 = (wp - 2*w0 + wm)/h**2
c_comp2 = w0*w2
cA2, cB2 = thA/np.tan(thA), thB/np.tan(thB)
est = (thA + thB - (cont_min - w0))/(np.tan(thA) + np.tan(thB))
say("\n== (c) composite read-out cone ==")
say(f"  constituents: c_A^2 = {cA2:.6f}, c_B^2 = {cB2:.6f}; composite c_comp^2 = omega0 omega0'' = {c_comp2:.6f}")
say(f"  composite rest energy omega0 = {w0:.6f}, inertial mass 1/omega0'' = {1/w2:.6f}; sum of constituent masses tan(thA)+tan(thB) = {np.tan(thA)+np.tan(thB):.6f}")
say(f"  mass-weighted estimate (theta_A+theta_B-B)/(tan theta_A + tan theta_B) = {est:.6f}")
say(f"  unbound reference (B=0): (theta_A+theta_B)/(tan theta_A+tan theta_B) = {(thA+thB)/(np.tan(thA)+np.tan(thB)):.6f}")
say(f"  composite inside the constituents' hull [{min(cA2,cB2):.6f}, {max(cA2,cB2):.6f}]: {min(cA2,cB2) <= c_comp2 <= max(cA2,cB2)}")
for ph in [0.1, 0.2, 0.4, 0.8]:
    phi = ph
    w0b, _ = bound_state(0.0)
    wpb, _ = bound_state(h, w0b); wmb, _ = bound_state(-h, w0b)
    cc2 = w0b*(wpb - 2*w0b + wmb)/h**2
    say(f"  phi={ph}: binding {cont_min - w0b:.5f}, c_comp^2 = {cc2:.6f}, inertial mass {h**2/(wpb - 2*w0b + wmb):.6f}, est (fixed mass) {(w0b)/(np.tan(thA)+np.tan(thB)):.6f}")

open(__file__.replace("check_4_qca_cone.py", "check_4_output.txt"), "w").write("\n".join(out) + "\n")
