"""c2: end-to-end numerical check of the exact linear identity
      d/d eps [ A(eps) - (d-1)/R V(eps) ]_{eps=0}  =  -(1/2) int_B w tau_lin
for geodesic balls of geodesic radius R in the metric g = delta + eps*h (h NOT conformally flat),
computed by shooting geodesics with their Jacobi fields (no linearization used on the left side).
d = 2 and d = 3. Vectorized over directions. Deterministic."""
import sys, time
import numpy as np, sympy as sp
from scipy.integrate import solve_ivp

def build(d):
    X = sp.symbols('x0:%d' % d)
    x, y = X[0], X[1]
    z = X[2] if d == 3 else sp.Integer(0)
    H = sp.zeros(d, d)
    H[0, 0] = sp.Rational(7, 10)*sp.sin(x + sp.Rational(3, 10)*y) + sp.Rational(1, 5)*x*y + sp.Rational(1, 4)*z**2
    H[0, 1] = H[1, 0] = sp.Rational(2, 5)*sp.cos(x/2 - y) + sp.Rational(1, 10)*x**2 + sp.Rational(1, 5)*z
    H[1, 1] = sp.Rational(9, 10)*sp.exp(-(x**2 + y**2)/2) + sp.Rational(3, 10)*y + sp.Rational(1, 3)*x*z
    if d == 3:
        H[0, 2] = H[2, 0] = sp.Rational(3, 10)*sp.sin(y*z + x) - sp.Rational(1, 7)*y
        H[1, 2] = H[2, 1] = sp.Rational(1, 4)*sp.cos(x + y + z) + sp.Rational(1, 6)*x*y
        H[2, 2] = sp.Rational(1, 2)*sp.exp(-(x**2 + z**2)) + sp.Rational(2, 5)*x
    dH = [[[sp.diff(H[a, b], X[c]) for c in range(d)] for b in range(d)] for a in range(d)]
    ddH = [[[[sp.diff(H[a, b], X[c], X[e]) for e in range(d)] for c in range(d)] for b in range(d)] for a in range(d)]
    def vec(expr_nested, shape):
        f = sp.lambdify(X, expr_nested, 'numpy')
        def F(P):  # P shape (d, N)
            out = f(*P)
            arr = np.empty(shape + (P.shape[1],))
            for idx in np.ndindex(*shape):
                v = out
                for i in idx:
                    v = v[i]
                arr[idx] = v  # broadcasts scalars
            return arr
        return F
    fH = vec([[H[a, b] for b in range(d)] for a in range(d)], (d, d))
    fdH = vec(dH, (d, d, d))
    fddH = vec(ddH, (d, d, d, d))
    tr = sum(H[i, i] for i in range(d))
    tau = sum(sp.diff(H[i, j], X[i], X[j]) for i in range(d) for j in range(d)) - sum(sp.diff(tr, xx, 2) for xx in X)
    ftau = sp.lambdify(X, tau, 'numpy')
    return fH, fdH, fddH, ftau

def geometry(P, eps, fH, fdH, fddH, d):
    """metric g (N,d,d), Christoffel Gam[n,a,b,c], dGam[n,a,b,c,f] at points P (d,N)."""
    g = np.eye(d)[None] + eps*np.moveaxis(fH(P), -1, 0)
    dg = eps*np.moveaxis(fdH(P), -1, 0)            # [n,a,b,c] = d_c g_ab
    ddg = eps*np.moveaxis(fddH(P), -1, 0)          # [n,a,b,c,f] = d_f d_c g_ab
    gi = np.linalg.inv(g)
    # L[n,e,b,c] = d_c g_eb + d_b g_ec - d_e g_bc   (dg[n,a,b,c] = d_c g_ab)
    L = dg + dg.transpose(0, 1, 3, 2) - np.einsum('nbce->nebc', dg)
    Gam = 0.5*np.einsum('nae,nebc->nabc', gi, L)
    # dL[n,e,b,c,f] = d_f L[n,e,b,c]   (ddg[n,a,b,c,f] = d_f d_c g_ab)
    dL = ddg + ddg.transpose(0, 1, 3, 2, 4) - np.einsum('nbcef->nebcf', ddg)
    # d_f ginv^{ab} = - ginv^{ae} (d_f g_ek) ginv^{kb}
    dgi = -np.einsum('nae,nekf,nkb->nabf', gi, dg, gi)
    dGam = 0.5*np.einsum('naef,nebc->nabcf', dgi, L) + 0.5*np.einsum('nae,nebcf->nabcf', gi, dL)
    return g, Gam, dGam

def run(d, R, x0, eps, fns, nang):
    fH, fdH, fddH = fns
    x0 = np.array(x0, float)
    if d == 2:
        th = 2*np.pi*np.arange(nang)/nang
        v = np.array([np.cos(th), np.sin(th)]); dvs = [np.array([-np.sin(th), np.cos(th)])]
        wang = np.full(nang, 2*np.pi/nang)
    else:
        nt, nph = nang
        u, wu = np.polynomial.legendre.leggauss(nt)
        T, Ph = np.meshgrid(np.arccos(u), 2*np.pi*np.arange(nph)/nph, indexing='ij')
        W = np.repeat(wu[:, None], nph, 1)*2*np.pi/nph/np.sin(T)   # coordinate measure dtheta dphi
        T, Ph, W = T.ravel(), Ph.ravel(), W.ravel()
        v = np.array([np.sin(T)*np.cos(Ph), np.sin(T)*np.sin(Ph), np.cos(T)])
        dvs = [np.array([np.cos(T)*np.cos(Ph), np.cos(T)*np.sin(Ph), -np.sin(T)]),
               np.array([-np.sin(T)*np.sin(Ph), np.sin(T)*np.cos(Ph), 0*T])]
        wang = W
    N = v.shape[1]; m = d - 1
    g0, _, _ = geometry(np.repeat(x0[:, None], 1, 1), eps, fH, fdH, fddH, d)
    G0 = g0[0]
    nv = np.sqrt(np.einsum('an,ab,bn->n', v, G0, v))
    u0 = v/nv
    du0 = [dv/nv - v*np.einsum('an,ab,bn->n', v, G0, dv)/nv**3 for dv in dvs]
    Y0 = np.concatenate([np.repeat(x0[:, None], N, 1), u0] + sum([[np.zeros((d, N)), du] for du in du0], []), axis=0)
    dim = Y0.shape[0]
    def rhs(s, Yf):
        Y = Yf.reshape(dim, N)
        P = Y[:d]; U = Y[d:2*d]
        g, Gam, dGam = geometry(P, eps, fH, fdH, fddH, d)
        acc = -np.einsum('nabc,bn,cn->an', Gam, U, U)
        out = [U, acc]
        for k in range(m):
            J = Y[2*d + 2*d*k: 3*d + 2*d*k]; Jd = Y[3*d + 2*d*k: 4*d + 2*d*k]
            Jdd = -np.einsum('nabcf,fn,bn,cn->an', dGam, J, U, U) - 2*np.einsum('nabc,bn,cn->an', Gam, U, Jd)
            out += [Jd, Jdd]
        return np.concatenate(out, axis=0).ravel()
    sn, sw = np.polynomial.legendre.leggauss(32)
    s_nodes = 0.5*R*(sn + 1); s_w = 0.5*R*sw
    sol = solve_ivp(rhs, (0, R), Y0.ravel(), method='DOP853', rtol=1e-12, atol=1e-14,
                    t_eval=np.concatenate([s_nodes, [R]]))
    def gram(Y):
        P = Y[:d]
        g, _, _ = geometry(P, eps, fH, fdH, fddH, d)
        Js = [Y[2*d + 2*d*k: 3*d + 2*d*k] for k in range(m)]
        M = np.array([[np.einsum('an,nab,bn->n', Ji, g, Jj) for Jj in Js] for Ji in Js])  # (m,m,N)
        return np.sqrt(np.linalg.det(np.moveaxis(M, -1, 0)))
    Ys = sol.y.reshape(dim, N, -1)
    A = np.sum(wang*gram(Ys[:, :, -1]))
    V = sum(wq*np.sum(wang*gram(Ys[:, :, q])) for q, wq in enumerate(s_w))
    return A, V

def chm_rhs(d, R, x0, ftau, n=64):
    x0 = np.array(x0, float)
    rn, rw = np.polynomial.legendre.leggauss(n)
    r = 0.5*R*(rn + 1); rw = 0.5*R*rw
    tot = 0.0
    if d == 2:
        na = 128; th = 2*np.pi*np.arange(na)/na
        for ri, wi in zip(r, rw):
            pts = x0[:, None] + ri*np.array([np.cos(th), np.sin(th)])
            tot += wi*ri*(R**2 - ri**2)/(2*R)*np.sum(ftau(*pts))*2*np.pi/na
    else:
        u, wu = np.polynomial.legendre.leggauss(40); nph = 80
        T, P = np.meshgrid(np.arccos(u), 2*np.pi*np.arange(nph)/nph, indexing='ij')
        W = np.repeat(wu[:, None], nph, 1)*2*np.pi/nph
        n3 = np.array([np.sin(T)*np.cos(P), np.sin(T)*np.sin(P), np.cos(T)])
        for ri, wi in zip(r, rw):
            pts = x0[:, None, None] + ri*n3
            tot += wi*ri**2*(R**2 - ri**2)/(2*R)*np.sum(W*ftau(*pts))
    return -0.5*tot

if __name__ == '__main__':
    cases = [(2, 0.8, (0.13, -0.21), 96), (3, 0.7, (0.1, -0.15, 0.05), (16, 32))]
    for d, R, x0, nang in cases:
        t0 = time.time()
        fH, fdH, fddH, ftau = build(d)
        fns = (fH, fdH, fddH)
        A0, V0 = run(d, R, x0, 0.0, fns, nang)
        Om = 2*np.pi if d == 2 else 4*np.pi
        print(f"d={d}: flat check A0={A0:.12f} (exact {Om*R**(d-1):.12f}), V0={V0:.12f} (exact {Om*R**d/d:.12f})", flush=True)
        est = {}
        for e in (1e-3, 2e-3):
            Ap, Vp = run(d, R, x0, e, fns, nang)
            Am, Vm = run(d, R, x0, -e, fns, nang)
            Fp = Ap - (d-1)/R*Vp; Fm = Am - (d-1)/R*Vm
            est[e] = (Fp - Fm)/(2*e)
            print(f"d={d}, eps={e}: dF/deps = {est[e]:.10f}   (dA/deps alone = {(Ap-Am)/(2*e):.10f}, dV/deps = {(Vp-Vm)/(2*e):.10f})", flush=True)
        rich = (4*est[1e-3] - est[2e-3])/3
        rhs = chm_rhs(d, R, x0, ftau)
        print(f"d={d}: Richardson dF = {rich:.10f};  -(1/2) int w tau = {rhs:.10f};  rel.diff = {abs(rich-rhs)/abs(rhs):.2e}   [{time.time()-t0:.0f}s]", flush=True)
