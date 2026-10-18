"""Specified finite analogues and continuum flow quadrature, not a net proof."""
import json
import numpy as np
import sympy as sp
from scipy.linalg import block_diag, expm
from scipy.integrate import solve_ivp, simpson


def spin(j):
    m = np.arange(j, -j-1, -1.)
    up = np.zeros((2*j+1, 2*j+1))
    for k in range(1, len(m)):
        up[k-1, k] = np.sqrt(j*(j+1)-m[k]*(m[k]+1))
    return (up+up.T)/2, np.diag(m)


def superoperator(fn, n):
    return np.column_stack([fn(e.reshape(n, n)).ravel() for e in np.eye(n*n)])


def axis_average(J):
    vals, vecs = np.linalg.eigh(J)
    ps = [vecs[:, abs(vals-v) < 1e-9] @ vecs[:, abs(vals-v) < 1e-9].conj().T
          for v in sorted(set(np.rint(vals).astype(int)))]
    return superoperator(lambda a: sum(p@a@p for p in ps), len(J))


def noise():
    Jx, Jz = [block_diag(spin(1)[i], spin(1)[i], spin(2)[i]) for i in [0, 1]]
    Qx, Qz = axis_average(Jx), axis_average(Jz)
    def haar(a):
        out = np.zeros_like(a)
        for r in range(2):
            for s in range(2):
                out[r*3:(r+1)*3, s*3:(s+1)*3] = np.trace(a[r*3:(r+1)*3, s*3:(s+1)*3])*np.eye(3)/3
        out[6:, 6:] = np.trace(a[6:, 6:])*np.eye(5)/5
        return out
    Q = superoperator(haar, 11)
    L = Qx+Qz-2*np.eye(121)
    vals, vecs = np.linalg.eigh(L)
    P = vecs[:, abs(vals) < 1e-10]@vecs[:, abs(vals) < 1e-10].conj().T
    assert np.linalg.norm(P-Q) < 1e-11
    rng = np.random.default_rng(20261012)
    v = (rng.normal(size=(11,11))+1j*rng.normal(size=(11,11))).ravel()
    lhs = float(np.real(-np.vdot(v, L@v)))
    rhs = float(np.linalg.norm(v-Qx@v)**2+np.linalg.norm(v-Qz@v)**2)
    assert abs(lhs-rhs) < 1e-10
    ux, uz = expm(-2j*np.pi*np.sqrt(2)*Jx), expm(-2j*np.pi*np.sqrt(3)*Jz)
    R = (superoperator(lambda a: ux@a@ux.conj().T, 11)
         +superoperator(lambda a: uz@a@uz.conj().T, 11))/2
    assert np.count_nonzero(abs(np.linalg.eigvals(R)-1) < 1e-9) == 5
    return dict(model='spin [1,1,2], tracial matrix analogue', fixed_dimension=5,
                two_rotations_fixed_dimension=5,
                projection_error=float(np.linalg.norm(P-Q)),
                axis_commutator_F=float(np.linalg.norm(Qx@Qz-Qz@Qx)),
                dissipative_identity=[lhs,rhs],
                convergence=[dict(t=t, norm=float(np.linalg.norm(expm(t*L)-Q,2))) for t in [1,10,60]])


def response(theta, n):
    z = sp.symbols('z')
    f = sp.exp(4-1/(z*(1-z)))*(1+sp.Rational(7,10)*(z-sp.Rational(1,2)))
    funcs = [sp.lambdify(z, sp.diff(f,z,j),'numpy') for j in range(4)]
    def ff(y,j):
        q = y-2
        out = np.zeros_like(q)
        good = (q>1e-6)&(q<1-1e-6)
        out[good] = funcs[j](q[good])
        return out
    xs = np.linspace(2,3,n)
    def rhs(t, p):
        y,j,k,r = p.reshape(4,n)
        return np.array([theta*ff(y,0),theta*ff(y,1)*j,
                         theta*(ff(y,2)*j*j+ff(y,1)*k),
                         theta*(ff(y,3)*j**3+3*ff(y,2)*j*k+ff(y,1)*r)]).ravel()
    sol = solve_ivp(rhs,(0,1),np.array([xs,np.ones(n),np.zeros(n),np.zeros(n)]).ravel(),
                    method='DOP853',rtol=2e-11,atol=2e-12)
    assert sol.success
    y,j,k,r = sol.y[:,-1].reshape(4,n)
    w = k/j
    schwarz = r/j-1.5*w*w
    E = simpson(w*w,x=xs)/(48*np.pi)
    E_stress = -simpson(schwarz,x=xs)/(24*np.pi)
    Da = [simpson((xs-a)*w*w,x=xs)/24 for a in [0,1,1.5,1.9]]
    assert abs(E-E_stress) < 2e-9
    return dict(theta=theta,grid=n,E=E,E_from_stress=E_stress,
                D=Da,D_ratios=[d/Da[0] for d in Da],
                loss=[Da[0]-d for d in Da], null_energy_prediction=[2*np.pi*a*E for a in [0,1,1.5,1.9]])


def fock_level4():
    # Occupation basis J_-1^4, J_-3 J_-1, J_-2^2, inner products 24,3,8.
    metric = sp.diag(24,3,8)
    L4, L22 = sp.Matrix([0,1,sp.Rational(1,2)]), sp.Matrix([sp.Rational(1,4),1,0])
    u = sp.Matrix([sp.Rational(1,2),-1,sp.Rational(3,4)])
    gram = sp.Matrix.hstack(L4,L22).T*metric*sp.Matrix.hstack(L4,L22)
    assert gram == sp.Matrix([[5,3],[3,sp.Rational(9,2)]])
    assert (u.T*metric*L4)[0] == (u.T*metric*L22)[0] == 0
    return dict(gram=str(gram), determinant=str(gram.det()),extra_even_norm=str((u.T*metric*u)[0]))


if __name__ == '__main__':
    print(json.dumps(dict(noise=noise(), response=[response(.05,2001),response(.05,4001),response(.2,4001)],
                          fock_level4=fock_level4(), scope='Specified diagnostics; no operator-closure or all-level character proof.'),indent=2))
