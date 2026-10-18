#!/usr/bin/env python3
"""Supplementary finite-code Monte Carlo diagnostic (rho=s=1, n=4096, L=256, q=1/1024).
Estimates unsigned-bin means, signed-code test risk and the Bayes four-action
risk using an 8192-angle approximation to the circle posterior. This quadrature
has no certified error bound; the diagnostic is not a proof. Test risk for a
given (U,H) is s^2 + rho^2 |U - mu w|^2.
Usage: python3 scripts/finite_code_risk_mc.py [trials] ; writes nothing."""
import math, sys, numpy as np
trials = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
rng = np.random.default_rng(7)
n, L, q, rho, s = 4096, 256.0, 1/1024, 1.0, 1.0
mu = 2*math.sqrt(2)/math.pi
grid = np.linspace(0, 2*math.pi, 8192, endpoint=False)
G = np.column_stack([np.cos(grid), np.sin(grid)])
acts = np.array([[1,0],[-1,0],[0,1],[0,-1]], float)
sig = []; bayes = []; ex_sig = []; ex_bayes = []; bins = {}
for t in range(trials):
    th = rng.uniform(0, 2*math.pi); U = np.array([math.cos(th), math.sin(th)])
    x = rng.normal(size=(n, 2)); y = rho*(x@U) + s*rng.normal(size=n)
    z = (y/rho)[:, None]*x
    nz = np.linalg.norm(z, axis=1); f = np.where(nz > L, L/np.maximum(nz, 1e-300), 1.0)
    v = z*f[:, None]; I = np.rint(v/q).astype(np.int64).sum(axis=0)
    J = int(np.argmax(np.abs(I))); sg = 1 if I[J] >= 0 else -1
    conf = int(abs(int(I[J]))*q/n >= 0.85)  # Nonconstant even at g=U; the finite estimator need not satisfy max|g_i|>=1/sqrt(2).
    w = np.zeros(2); w[J] = sg
    sig.append(s**2 + rho**2*np.sum((U - mu*w)**2)); ex_sig.append(2*mu*(np.max(np.abs(U)) - U@w))
    # exact posterior on the circle (uniform prior): log L(u) = rho/s^2 * u.b - rho^2/(2 s^2) u^T A u
    b = x.T@y; A = x.T@x
    ll = (rho/s**2)*(G@b) - (rho**2/(2*s**2))*np.einsum('ij,jk,ik->i', G, A, G)
    p = np.exp(ll - ll.max()); p /= p.sum(); m = p@G
    bayes.append(s**2 + rho**2*(1 + mu**2 - 2*mu*np.max(np.abs(m))))
    ex_bayes.append(2*mu*(np.max(np.abs(U)) - np.max(np.abs(m))))
    bins.setdefault((J, conf), []).append(U[J])
sig = np.array(sig); bayes = np.array(bayes)
print(f"trials {trials}")
ex_sig = np.array(ex_sig); ex_bayes = np.array(ex_bayes)
print(f"excess over ideal lower bound (paired with the ||U||_inf control variate; risk = {2-mu**2:.5f} + excess):")
print(f"   signed code excess {ex_sig.mean():.5f} +- {ex_sig.std()/math.sqrt(trials):.5f}   => risk {2-mu**2+ex_sig.mean():.5f}")
print(f"   Bayes 4-action excess {ex_bayes.mean():.5f} +- {ex_bayes.std()/math.sqrt(trials):.5f}   => risk {2-mu**2+ex_bayes.mean():.5f}")
print(f"signed code    mean risk {sig.mean():.5f} +- {sig.std()/math.sqrt(trials):.5f}   (certified bound 1.414155)")
print(f"Bayes 4-action mean risk {bayes.mean():.5f} +- {bayes.std()/math.sqrt(trials):.5f}   (ideal lower bound {2-mu**2:.5f})")
for k, vals in sorted(bins.items()):
    vals = np.array(vals); print(f"unsigned bin (axis {k[0]}, conf {k[1]}): n={len(vals):5d}  mean U_J = {vals.mean():+.4f} +- {vals.std()/math.sqrt(len(vals)):.4f}")
tot = sum(len(v) for v in bins.values())
allv = np.concatenate([np.array(v) for v in bins.values()])
cond_var = sum(len(v)*np.var(v) for v in bins.values())/tot
print(f"E[U_J^2] overall = {np.mean(allv**2):.4f};  residual after best bin-mean response = {cond_var:.4f}  (E y^2 baseline 2, unsigned optimum 2 - rho^2*E[(E[U_J|M])^2]*E[x_J^2] ~ 2)")
