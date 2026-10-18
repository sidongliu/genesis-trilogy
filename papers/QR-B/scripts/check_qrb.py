"""Informed self-check of B v2; analytic proofs remain in the manuscript.

Uses independently assembled full body/reference and mixed-port instruments,
Schrodinger-picture ODEs, and a finite resonant contact with correlated outputs.
Finite Fock calculations diagnose the exact infinite-oscillator identities.
"""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import expm, eigvalsh
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1., -1.])
I2 = np.eye(2)

def trace_norm(a):
    return float(np.sum(np.abs(eigvalsh((a + a.conj().T) / 2))))

def osc(d):
    b = np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex)
    return b, b + b.conj().T, 1j * (b.conj().T - b), b.conj().T @ b

def gibbs(d, nT):
    q = nT / (nT + 1)
    weights = (1 - q) * q ** np.arange(d)
    return np.diag(weights / weights.sum()), float(q ** d)

def expect(rho, op):
    return float(np.trace(rho @ op).real)

rows = []
for nT, d in [(0.2, 30), (0.5, 44), (2., 90)]:
    b, Q, P, n = osc(d)
    tau, tail = gibbs(d, nT)
    parity = np.diag((-1.) ** np.arange(d))
    R = np.block([[np.eye(d), np.zeros((d, d))],
                  [np.zeros((d, d)), parity]])
    k, m, v = .2, -.7, .6
    a = m * np.sqrt(k)
    D = expm(-1j * a * Q)
    U = np.block([[D, np.zeros((d, d))],
                  [np.zeros((d, d)), D.conj().T]])
    echo = R @ U @ R
    echo_res = np.linalg.norm(echo - np.kron(I2, D), 2)
    # Bell body/reference; first R is explicitly included on a Gibbs state.
    bell = np.array([1, 0, 0, 1], complex) / np.sqrt(2)
    bodyref = np.outer(bell, bell.conj())
    initial = np.kron(bodyref, tau)  # body, reference, oscillator
    gate = echo.reshape(2, d, 2, d)
    lifted = np.einsum('abij,rs->arbi sj', gate, I2).reshape(4*d, 4*d)
    final = lifted @ initial @ lifted.conj().T
    target = np.kron(bodyref, D @ tau @ D.conj().T)
    oldref_error = np.linalg.norm(final - target)
    displaced = D @ tau @ D.conj().T
    kappa = min(np.pi / (8 * abs(m) * np.sqrt(k)),
                1 / (2 * np.sqrt(2*nT+1)))
    port = (I2 + v*Z) / 2
    read = expm(-1j * kappa * np.kron(P, Y))
    post = read @ np.kron(displaced, port) @ read.conj().T
    predicted = -v*np.exp(-2*kappa*kappa*(2*nT+1))*np.sin(4*kappa*a)
    actual = expect(post, np.kron(np.eye(d), X))
    read_added = expect(post, np.kron(n, I2)) - expect(displaced, n)
    gamma = abs(predicted)
    trials = int(np.ceil(2*np.log(20)/gamma**2))
    exact_sign_error = float(binom.cdf(trials//2, trials, (1+gamma)/2))
    rows.append(dict(nT=nT, dimension=d, thermal_tail=tail,
        echo_operator_residual=float(echo_res), body_oldreference_error=float(oldref_error),
        P_mean=expect(displaced, P), P_variance=expect(displaced, P@P)-expect(displaced,P)**2,
        source_added=expect(displaced,n)-nT, binary_mean=actual,
        binary_mean_formula=predicted, read_added=read_added,
        read_added_formula=kappa*kappa, sufficient_trials=trials,
        exact_binomial_error_ties_fail=exact_sign_error))
    assert echo_res < 1e-12 and oldref_error < 1e-12
    assert abs(actual-predicted) < 1e-10
    assert abs(read_added-kappa*kappa) < 1e-9
    assert exact_sign_error <= .05

# Independent lab-frame dynamical test: sine-squared finite pulse and free rotation.
d, omega, duration, kappa = 16, 1.3, 2.4, .31
b,Q,P,n = osc(d)
H0 = np.kron(omega*n,I2)
PY,QY = np.kron(P,Y),np.kron(Q,Y)
def derivative(t,u):
    g = 2*kappa/duration*np.sin(np.pi*t/duration)**2
    H = H0 + g*(PY*np.cos(omega*t)+QY*np.sin(omega*t))
    return (-1j*H@u.reshape(2*d,2*d)).ravel()
sol = solve_ivp(derivative, (0,duration), np.eye(2*d,dtype=complex).ravel(),
                method='DOP853', rtol=2e-11, atol=2e-12)
lab = sol.y[:,-1].reshape(2*d,2*d)
exact = expm(-1j*H0*duration)@expm(-1j*kappa*PY)
lab_error = float(np.linalg.norm(lab-exact,2))
assert lab_error < 2e-8

# Retain a classical record correlated with the post-read oscillator and swap it.
# Smaller cutoff; repeat at larger cutoff to diagnose the finite boundary error.
swap_rows=[]
for d in (12,18):
    b,Q,P,n=osc(d)
    tau,tail=gibbs(d,.3)
    D=expm(-1j*.21*Q)
    Vr=expm(-1j*.22*np.kron(P,Y))
    state=Vr@np.kron(D@tau@D.conj().T,(I2+.6*Z)/2)@Vr.conj().T
    record_blocks=[]
    for y in (-1,1):
        effect=(I2+y*X)/2
        block=np.einsum('arbs,sr->ab',state.reshape(d,2,d,2),effect)
        record_blocks.append(block)
    # b,c,record order. Fresh c is independent before the actual contact.
    before=np.zeros((d*d*2,d*d*2),complex)
    for i,block in enumerate(record_blocks):
        flag=np.diag([int(i==0),int(i==1)])
        before+=np.kron(np.kron(block,tau),flag)
    contact=expm(-.5j*np.pi*(np.kron(b.conj().T,b)+np.kron(b,b.conj().T)))
    gate=np.kron(contact,I2)
    after=gate@before@gate.conj().T
    phase=np.diag((-1j)**np.arange(d))
    target=np.zeros_like(after)
    for i,block in enumerate(record_blocks):
        flag=np.diag([int(i==0),int(i==1)])
        target+=np.kron(np.kron(tau,phase@block@phase.conj().T),flag)
    error=.5*trace_norm(after-target)
    record_marginal_before=np.array([np.trace(x).real for x in record_blocks])
    record_marginal_after=np.einsum('abrabs->rs',after.reshape(d,d,2,d,d,2)).diagonal().real
    swap_rows.append(dict(dimension=d,thermal_tail=tail,
        correlated_swap_half_trace_error=error,
        record_marginal_error=float(np.max(abs(record_marginal_after-record_marginal_before)))))
assert swap_rows[-1]['correlated_swap_half_trace_error'] < 1e-7

# Existing analytic price and task statements, independently recalculated.
prices=[]
for eps in (.1,.05,.01,.001):
    ell=-.5*np.log1p(-2*eps)
    theta=np.arccos(2*eps-1)
    bound=theta*(1-2*eps)/(4*np.sqrt(eps*(1-eps)))-.5
    gaussian=(np.sqrt(1+np.pi**2/(4*ell))-1)/2
    coherent=np.pi**2/(16*ell)
    prices.append(dict(eps=eps,lower=bound,gaussian=gaussian,coherent=coherent))
    assert bound < gaussian < coherent
xstar=brentq(lambda x: np.tan(x/2)-x,1.,3.)
zeta=(1-np.cos(xstar))/xstar
eps=.1
p=(1-2*np.sqrt(eps*(1-eps)))/(1-np.cos(xstar))
overlap=1-p*(1-np.cos(xstar))
helstrom=(1-np.sqrt(1-overlap**2))/2
assert abs(helstrom-eps)<1e-14

output=dict(thermal_instrument=rows,lab_profile_operator_error=lab_error,
    correlated_finite_swap=swap_rows,analytic_price_families=prices,
    signed_delay=dict(xstar=xstar,zeta=zeta,saturated_error=helstrom),
    scope='Informed self-check, not a blind or cross-model audit; finite Fock diagnostics do not certify truncation or total apparatus stress/heat.')
(ROOT/'CHECK_OUTPUT.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output,indent=2))
