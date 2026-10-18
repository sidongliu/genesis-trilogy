"""Finite checks for the G record/source interface. No upstream code imported."""
import json
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(20261012)
X = np.array([[0, 1], [1, 0]], complex)
Z = np.diag([1, -1]).astype(complex)
I = np.eye(2)
def density(d):
    a = rng.normal(size=(d, d)) + 1j*rng.normal(size=(d, d))
    a = a @ a.conj().T
    return a/np.trace(a)

max_saturation = 0.
max_random_excess = 0.
for d in [2, 3, 5, 8]:
    for _ in range(30):
        rho0, rho1 = density(d), density(d)
        difference = rho0-rho1
        vals, vecs = np.linalg.eigh(difference)
        H = vecs[:, vals > 0] @ vecs[:, vals > 0].conj().T
        D = .5*np.sum(np.abs(vals))
        actual = np.trace(difference @ H).real
        max_saturation = max(max_saturation, abs(actual-D))
        assert abs(actual-D) < 2e-14
        effect = density(d)
        effect /= np.linalg.eigvalsh(effect).max()
        contrast = abs(np.trace(difference @ effect).real)
        max_random_excess = max(max_random_excess, contrast-D)
        assert contrast <= D+2e-14

# Program labels need not be central. Both branches have spectrum {0,1}.
R0, R1 = (I+Z)/2, (I+X)/2
A = np.zeros((4, 4), complex)
A[:2, :2], A[2:, 2:] = R0, R1
plus = np.array([1,1])/np.sqrt(2)
v = np.r_[np.array([1,0]), plus]/np.sqrt(2)
Q = np.outer(v,v.conj())
P0 = np.diag([1,1,0,0])
assert np.linalg.norm(A@Q-Q@A) < 1e-14
assert np.linalg.norm(P0@Q-Q@P0) > .6
Shift = np.zeros((4,4),complex)
Shift[:2,:2], Shift[2:,2:] = Z, X+3*I
assert np.linalg.norm(Shift@Q-Q@Shift) > 2.
three = np.zeros((6,6),complex)
three[:2,:2],three[2:4,2:4],three[4:,4:]=Z,Z+3*I,Z
off = np.zeros((6,6),complex)
off[0,4]=1.
label=np.diag([1,1,0,0,0,0])
assert np.linalg.norm(three@off-off@three) < 1e-14
assert np.linalg.norm(label@off-off@label) == 1.

def law(gamma, omega, tau):
    gz = np.array([[-2*gamma, omega],[-omega,0.]])
    gx = np.array([[0.,omega],[-omega,-2*gamma]])
    ez, ex = expm(gz*tau), expm(gx*tau)
    f, b = ez[1,1], ez[0,1]
    eps, qp, qm = (1-f)/2, (1+b)/2, (1-b)/2
    T = np.array([[1-eps,eps,0,0],
                  [0,0,qp,qm],
                  [0,0,1-eps,eps],
                  [qm,qp,0,0]])
    r = np.array([1-eps,qm,eps,qm])
    # Independently recover rows and pre-read source from Cartesian Bloch.
    states = [(0,np.array([0.,1.])),(1,np.array([0.,-1.])),
              (1,np.array([-1.,0.])),(0,np.array([1.,0.]))]
    rows, source = [], []
    for p, vector in states:
        x,z = (ez if p==0 else ex)@vector
        pr0 = (1+(z if p==0 else x))/2
        rows.append([pr0,1-pr0,0,0] if p==0
                    else [0,0,1-pr0,pr0])
        source.append(pr0)
    assert np.max(np.abs(T-np.array(rows))) < 2e-14
    assert np.max(np.abs(r-source)) < 2e-14
    assert np.min(T) > -2e-14
    pi = np.array([qm,eps,qp,eps])/(1+2*eps)
    assert np.max(np.abs(pi@T-pi)) < 2e-14
    assert abs(pi@r-(.5-b/(2*(1+2*eps)))) < 2e-14
    return T,r,f,eps,qp,qm

max_window_excess = 0.
max_robust_excess = 0.
for gamma in [.03,.1,1.,10.,100.]:
    for omega in [.01,.1,1.]:
        for tau in [.2,1.,2.]:
            T,r,f,eps,qp,qm = law(gamma,omega,tau)
            P = qp*qm
            targets = [eps+f*qm*qm/(1-P),eps+f*qm/(1-P)]
            for state,target in zip([1,3],targets):
                mu = np.eye(4)[state]
                actual = mu.copy()
                accumulated = 0.
                for n in range(101):
                    bound = n*eps+P**(n//2)
                    excess = abs(mu@r-target)-bound
                    max_window_excess=max(max_window_excess,excess)
                    assert excess < 2e-12
                    perturbation = 1e-5*rng.normal(size=4)
                    rp = np.clip(r+perturbation,0,1)
                    c = np.max(np.abs(rp-r))
                    rb = bound+accumulated+c
                    excess = abs(actual@rp-target)-rb
                    max_robust_excess=max(max_robust_excess,excess)
                    assert excess < 2e-12
                    # Nonstationary corrupted execution, row TV measured exactly.
                    delta = 1e-5*(1+rng.random())
                    noisy = rng.dirichlet(np.ones(4),size=4)
                    Tp = (1-delta)*T+delta*noisy
                    accumulated += np.max(.5*np.abs(Tp-T).sum(axis=1))
                    actual = actual@Tp
                    mu=mu@T

T,r,f,eps,qp,qm=law(100.,.1,1.)
source_numbers = {}
for n in [1000,100000]:
    source_numbers[str(n)] = [
        float(np.eye(4)[i]@np.linalg.matrix_power(T,n)@r) for i in [1,3]]

costs=[]
for delta in [1e-2,1e-4,1e-6]:
    c=(2*np.sqrt(delta)+delta)**2/3
    peak=int(np.sqrt((1-c)/c)) if c<1 else 1
    Ms=np.arange(max(1,peak-5),peak+6)
    L=max(Ms/(1+c*(Ms*Ms-1)))
    N=int(np.ceil(np.pi/(2*np.arcsin(np.sqrt(delta)))))
    assert np.sin(np.pi/(2*N))**2 <= delta+1e-14
    costs.append({"delta":delta,"L":float(L),"N":N})

print(json.dumps({
    "record_pairs":120,"max_trace_distance_saturation_residual":max_saturation,
    "max_random_effect_excess":max_random_excess,
    "bloch_parameter_cases":45,"window_steps_per_history":101,
    "max_window_excess":max_window_excess,
    "max_robust_window_excess":max_robust_excess,
    "sources":source_numbers,"sharp_costs":costs,
    "status":"passed"},indent=2))
