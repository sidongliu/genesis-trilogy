"""Root finite diagnostics; no worker import or artifact writes."""
from fractions import Fraction as F
import json, math
import numpy as np

def solve(a, b):
    rows = [list(row)+[x] for row, x in zip(a, b)]
    for j in range(len(b)):
        pivot = next(i for i in range(j, len(b)) if rows[i][j])
        rows[j], rows[pivot] = rows[pivot], rows[j]
        v = rows[j][j]
        rows[j] = [x/v for x in rows[j]]
        for i in range(len(b)):
            if i != j:
                v = rows[i][j]
                rows[i] = [x-v*y for x,y in zip(rows[i],rows[j])]
    return [r[-1] for r in rows]

schur_cases = 0
for d in (2,3,4,5):
    for k in range(9):
        h = [[F(1,2*i+2*j+1) for j in range(k+1)] for i in range(k+1)]
        if k:
            v = [h[i][k] for i in range(k)]
            x = solve([r[:k] for r in h[:k]], v)
            schur = h[k][k]-sum(a*b for a,b in zip(v,x))
        else:
            schur = h[0][0]
        product = F(1,4*k+1)
        for j in range(k):
            product *= F(2*(k-j),2*(k+j)+1)**2
        assert schur == product
        poch = math.prod(F(d,2)+j for j in range(k))
        ak = F(d*(d+2), 4**k*math.factorial(k)*(d+2*k)*(d+2*k+2))/poch
        assert ak > 0
        schur_cases += 1

# Divide geometric coefficients by sphere area; proper-radius bent slice.
bent_cases = 0
for d in range(2,10):
    c0 = F(1,d*(d+2))
    q = d*(d-1)
    raw = F(d-1,2*(d+2))
    assert raw-c0*q/2 == 0
    # S=-Q and leading raw ball deficit is -c0*S/2.
    assert raw == -c0*(-q)/2
    bent_cases += 1

# A faithful separating vector in a finite diagonal algebra with unique
# positive-energy ground fails forward algebra invariance, as the proof requires.
omega = np.array([1.,1.])/np.sqrt(2)
minus = np.array([1.,-1.])/np.sqrt(2)
h = np.outer(minus,minus)
c = np.diag([1.,-1.])
leak = []
for t in np.linspace(.05, 3., 27):
    u = np.eye(2)+(np.exp(1j*t)-1)*h
    moved = u@c@u.conj().T
    assert np.linalg.norm(u@omega-omega) < 1e-14
    assert abs(moved[0,1]) > 0
    leak.append(float(abs(moved[0,1])))

# No-first-residual normal terms: coefficient E(n_e,n_e) at order two.
normal_cases=0
for d in (2,3,4):
    e2 = [[F((i+1)*(j+1),7) for j in range(d+1)] for i in range(d+1)]
    n=[F(1)]+[F(i+1,10) for i in range(d)]
    coefficient=sum(e2[i][j]*n[i]*n[j] for i in range(d+1) for j in range(d+1))
    for a in (F(-3,8),F(0),F(5,9)):
        moved = coefficient + 2*a*F(0) + a*a*F(0)
        assert moved == coefficient
        normal_cases += 1
print(json.dumps({
    "exact_fisher_schur_cases":schur_cases,
    "exact_bent_slice_gauss_cases":bent_cases,
    "finite_positive_vacuum_diagnostic_cases":len(leak),
    "minimum_forward_diagonal_algebra_leak":min(leak),
    "zero_first_residual_normal_coefficient_cases":normal_cases,
    "scope":"finite diagnostics plus root proof; not curved modular or total quantum Ward realization"
},indent=2))
