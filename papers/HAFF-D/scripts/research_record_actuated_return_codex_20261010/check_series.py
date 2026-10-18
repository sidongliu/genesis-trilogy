"""Exact rational Dyson coefficients; independent of the joint ODE code."""
from pathlib import Path
import json
import math
import sympy as s

HERE = Path(__file__).resolve().parent

def series(r, sign):
    m = 4
    id2 = s.eye(2)
    xx = s.Matrix([[0,1],[1,0]])
    yy = s.Matrix([[0,-s.I],[s.I,0]])
    zz = s.diag(1,-1)
    py = (id2+yy)/2
    cy = s.kronecker_product(id2-py,s.eye(4))+s.kronecker_product(py,xx,id2)
    sw = s.zeros(8)
    for p in range(2):
        for q in range(2):
            for b in range(2):
                sw[4*b+2*q+p,4*p+2*q+b] = 1
    pr = s.kronecker_product(s.eye(m+1),id2,s.diag(0,1),id2)
    zp = s.kronecker_product(s.eye(m+1),zz,s.eye(4))
    hh = s.zeros(8*(m+1))
    for j in range(1,m+1):
        gate = cy if j == r else sw if j == r+1 else s.eye(8)
        hh[8*j:8*(j+1),8*(j-1):8*j] = j*gate
        hh[8*(j-1):8*j,8*j:8*(j+1)] = j*gate.conjugate().T
    # Nonzero record potential; it must not be omitted when checking the witness.
    hh += pr/7
    zero = s.zeros(8*(m+1),1)
    start = zero.copy()
    start[0] = s.Rational(1,2)
    start[1] = s.Rational(1,2)
    start[4] = sign*s.Rational(1,2)
    start[5] = sign*s.Rational(1,2)
    # H(t)=hh+epsilon*t^2*Z/2; epsilon=lambda*delta acceleration.
    order = 2*r+3
    uu, vv = [start], [zero]
    for n in range(1,order+1):
        uu.append(-s.I*hh*uu[n-1]/n)
        term = zp*uu[n-3]/2 if n>=3 else zero
        vv.append(-s.I*(hh*vv[n-1]+term)/n)
    coeffs = []
    for n in range(order+1):
        a = sum(((uu[j].conjugate().T*pr*vv[n-j])[0] for j in range(n+1)),s.S(0))
        coeffs.append(s.simplify(2*s.re(a)))
    assert all(x == 0 for x in coeffs[:order]),coeffs
    expected = sign*s.factorial(r)**2/(6*s.factorial(r)*s.factorial(r-1)*(r+3))
    assert coeffs[order] == expected,(r,sign,coeffs[-1],expected)
    return coeffs[order]

if __name__ == '__main__':
    assert not (HERE/'FREEZE.sha256').exists()
    rows = []
    for r in [1,2,3]:
        a,b = series(r,1),series(r,-1)
        v = s.Rational(9,10)*a+s.Rational(1,10)*b
        rows.append(dict(read_edge=r,first_nonzero_power=2*r+3,
            positive_x_coefficient=str(a),negative_x_coefficient=str(b),
            old_reference_purified_X_polarization='4/5',combined_coefficient=str(v),
            omitted_lower_coefficients='all exactly zero',
            scope='Exact Dyson witness on arbitrary positive graph weights; not a finite-clock approximation to the scalar field'))
        print(rows[-1],flush=True)
    (HERE/'SERIES.json').write_text(json.dumps(rows,indent=2)+'\n')
