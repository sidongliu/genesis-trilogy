"""c4: multi-frame lemma. D=d+1 spacetime, signature (-,+,...,+).
(a) Quadratic forms A with A(u)=0 on the slice {u.u=-1, u.k=s} form the 1-dim space spanned by s^2 eta + k k
    (numerical nullspace from sampled slice points), for timelike and spacelike k, d=2,3,4.
(b) For a random traceless conserved T(k) at timelike/spacelike k, the relation G_uu = (1/2) M(|k_s^u|) T_uu for all
    timelike u admits a solution G iff M is constant: least-squares residual over G vanishes for constant M and
    is bounded away from 0 for M(q)=1/(1+l^2 q^2).
(c) Null k: T = b k k is conserved and traceless; G_uu = (1/2) M T_uu still forces M constant on (0,inf).
Deterministic seed."""
import numpy as np
rng = np.random.default_rng(20261006)

def eta(D):
    e = np.eye(D); e[0, 0] = -1; return e

def sym_basis(D):
    B = []
    for i in range(D):
        for j in range(i, D):
            E = np.zeros((D, D)); E[i, j] = E[j, i] = 1; B.append(E)
    return B

def random_timelike_unit(D, k=None, s=None, scale=2.0):
    # if k,s given: sample u with u.u=-1 and u.k = s (k in lab components, lower index via eta)
    while True:
        v = rng.normal(size=D-1)*scale
        u = np.concatenate([[np.sqrt(1 + v @ v)], v])
        if k is None:
            return u
        return u

def slice_points(D, k, s, n):
    """points on {u.u=-1, u.k=s}: parametrize u = a e_k + w, solve; generic method: random search via projection"""
    E = eta(D); kl = E @ k  # k_mu
    pts = []
    tries = 0
    while len(pts) < n and tries < 200000:
        tries += 1
        v = rng.normal(size=D-1)*rng.uniform(0.1, 3.0)
        # u = (u0, v) with u0 = sqrt(1+v.v); adjust along a direction to satisfy u.k = s by 1D Newton on scale of a component
        # simpler: choose v random, then solve for last spatial component c so that constraints hold
        def f(c):
            vv = v.copy(); vv[-1] = c
            u = np.concatenate([[np.sqrt(1 + vv @ vv)], vv])
            return u @ kl - s, u
        # scan for sign change
        cs = np.linspace(-20, 20, 801)
        vals = np.array([f(c)[0] for c in cs])
        idx = np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
        if len(idx) == 0:
            continue
        a, b = cs[idx[0]], cs[idx[0]+1]
        for _ in range(80):
            m = 0.5*(a + b)
            if np.sign(f(m)[0]) == np.sign(f(a)[0]): a = m
            else: b = m
        pts.append(f(0.5*(a + b))[1])
    return np.array(pts)

out = []
for D in (3, 4, 5):
    E = eta(D)
    for kind in ('timelike', 'spacelike'):
        if kind == 'timelike':
            k = np.concatenate([[1.7], rng.normal(size=D-1)*0.5])
            s = -2.5  # need |u.k| >= sqrt(-k^2)
        else:
            k = np.concatenate([[0.3], rng.normal(size=D-1)])
            s = 0.4
        kl = E @ k
        P = slice_points(D, k, s, 60)
        B = sym_basis(D)
        Mat = np.array([[u @ Bb @ u for Bb in B] for u in P])
        sv = np.linalg.svd(Mat, compute_uv=False)
        null_dim = int(np.sum(sv < 1e-9*sv[0]))
        # check that s^2 eta + k k (lower indices) is in the nullspace
        A = s**2*E + np.outer(kl, kl)
        resid = max(abs(u @ A @ u) for u in P)
        out.append(f"(a) D={D} {kind}: nullspace dim = {null_dim}, max|A(u)| for s^2 eta+kk on slice = {resid:.2e}")

# (b) multiplier test
def random_traceless_conserved_T(D, k):
    E = eta(D); kl = E @ k
    # basis of symmetric T_{mu nu} (lower) with k^mu T_{mu nu} = 0 and eta^{mu nu} T_{mu nu} = 0
    B = sym_basis(D)
    Einv = np.linalg.inv(E)
    cons = []
    for nu in range(D):
        cons.append([ (k @ Bb)[nu] for Bb in B])   # k^mu T_mu nu with upper k
    cons.append([np.trace(Einv @ Bb) for Bb in B])
    C = np.array(cons)
    _, S, Vt = np.linalg.svd(C)
    null = Vt[np.sum(S > 1e-10):]
    c = null.T @ rng.normal(size=null.shape[0])
    return sum(ci*Bb for ci, Bb in zip(c, B))

for D in (3, 4):
    E = eta(D)
    for kind in ('timelike', 'spacelike'):
        k = np.concatenate([[1.7], rng.normal(size=D-1)*0.5]) if kind == 'timelike' else np.concatenate([[0.3], rng.normal(size=D-1)])
        kl = E @ k
        k2 = k @ E @ k
        T = random_traceless_conserved_T(D, k)
        us = [random_timelike_unit(D) for _ in range(400)]
        B = sym_basis(D)
        for name, M in (('const', lambda q: 1.0), ('1/(1+q^2)', lambda q: 1.0/(1 + q**2)), ('1+0.3q^2', lambda q: 1 + 0.3*q**2)):
            rows = []; rhs = []
            for u in us:
                q = np.sqrt(max(k2 + (u @ kl)**2, 0))
                rows.append([u @ Bb @ u for Bb in B]); rhs.append(0.5*M(q)*(u @ T @ u))
            rows = np.array(rows); rhs = np.array(rhs)
            sol, res, rk, sv = np.linalg.lstsq(rows, rhs, rcond=None)
            rel = np.linalg.norm(rows @ sol - rhs)/np.linalg.norm(rhs)
            out.append(f"(b) D={D} {kind} k^2={k2:+.3f} M={name}: relative LS residual = {rel:.2e}")

# (c) null k
for D in (4,):
    E = eta(D)
    n = rng.normal(size=D-1); n /= np.linalg.norm(n)
    k = np.concatenate([[1.0], n]); kl = E @ k
    T = np.outer(kl, kl)
    cons = np.max(np.abs(k @ T)); tr = np.trace(np.linalg.inv(E) @ T)
    us = [random_timelike_unit(D) for _ in range(400)]
    B = sym_basis(D)
    for name, M in (('const', lambda q: 1.0), ('1/(1+q^2)', lambda q: 1.0/(1 + q**2))):
        rows = np.array([[u @ Bb @ u for Bb in B] for u in us])
        rhs = np.array([0.5*M(abs(u @ kl))*(u @ T @ u) for u in us])
        sol = np.linalg.lstsq(rows, rhs, rcond=None)[0]
        rel = np.linalg.norm(rows @ sol - rhs)/np.linalg.norm(rhs)
        out.append(f"(c) D={D} null k (|k.T|={cons:.1e}, tr={tr:.1e}) M={name}: relative LS residual = {rel:.2e}")
print("\n".join(out))
