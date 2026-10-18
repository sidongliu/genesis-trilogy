"""Matched Gaussian regulator vacuum energy and its analytic local UV coefficient."""
from pathlib import Path
import json
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.linalg import eig_banded
from scipy.sparse import coo_matrix, diags, bmat

ROOT=Path(__file__).resolve().parent
assert not (ROOT/'FREEZE.sha256').exists()
a,ap,m=sp.symbols('a ap m',real=True)
B=sp.Matrix([[0,-a],[a,0]])
Cp=sp.Matrix([[0,-ap],[0,a*a+m*m]])
Bp=sp.Matrix([[0,-ap],[ap,0]])
E=sp.simplify(Cp-Bp/2+B*B/4)
assert sp.simplify(sp.trace(E)-m*m-a*a/2)==0
L=12.;support=1.6;lam=np.sqrt(2/np.pi)
def aval(x):
    u=x/support
    return lam*np.exp(-1/(1-u*u)) if abs(u)<1 else 0.
integ=quad(lambda x:aval(x)**2,-support,support,epsabs=2e-14,epsrel=2e-14)[0]
pred=integ/(8*np.pi)
rows=[]
dense_check=None
for n in [48,96,192,384,768,1536]:
    dx=L/(n+1)
    rr=[];cc=[];dd=[];av=[]
    for i in range(n+1):
        if i>0:rr.append(i);cc.append(i-1);dd.append(-1/dx);av.append(.5)
        if i<n:rr.append(i);cc.append(i);dd.append(1/dx);av.append(.5)
    D=coo_matrix((dd,(rr,cc)),shape=(n+1,n)).tocsr()
    Q=coo_matrix((av,(rr,cc)),shape=(n+1,n)).tocsr()
    mids=-L/2+dx*(np.arange(n+1)+.5)
    A=diags([aval(x) for x in mids])@Q
    DtD=D.T@D;eye=diags(np.ones(n));zero=None
    mat=bmat([[DtD,D.T@A,zero],[A.T@D,DtD+A.T@A+eye,-eye],[zero,-eye,DtD+2*eye]],format='csr')
    perm=np.arange(3*n).reshape(3,n).T.ravel()
    C=mat[perm][:,perm].tocoo()
    keep=C.row>=C.col
    offset=C.row[keep]-C.col[keep]
    assert max(offset)<=4
    band=np.zeros((5,3*n))
    band[offset,C.col[keep]]=C.data[keep]
    vals=eig_banded(band,lower=True,eigvals_only=True,check_finite=False)
    assert vals[0]>0
    kp=(2/dx*np.sin(np.pi*np.arange(1,n+1)/(2*(n+1))))**2
    mm=(3-np.sqrt(5))/2;mp=(3+np.sqrt(5))/2
    free=np.sqrt(kp).sum()+np.sqrt(kp+mm).sum()+np.sqrt(kp+mp).sum()
    ev=float((np.sqrt(vals).sum()-free)/2)
    if n==48:
        dense_vals=np.linalg.eigvalsh(mat.toarray())
        dense_shift=float((np.sqrt(dense_vals).sum()-free)/2)
        dense_check={'sites':n,'dense_shift':dense_shift,
                     'band_shift':ev,'difference':abs(dense_shift-ev)}
        assert abs(dense_shift-ev)<2e-10
    rows.append({'sites':n,'dx':dx,'cutoff_proxy':1/dx,'matched_vacuum_energy_shift':ev})
    rows[-1]['log_subtracted_shift_mu_one']=ev-pred*np.log(1/dx)
slopes=[]
for before,after in zip(rows[:-1],rows[1:]):
    slope=(after['matched_vacuum_energy_shift']-before['matched_vacuum_energy_shift'])/np.log(after['cutoff_proxy']/before['cutoff_proxy'])
    slopes.append({'sites':[before['sites'],after['sites']],'log_slope':float(slope),
                   'relative_difference_from_predicted':float(slope/pred-1)})
out={'minimal_operator_potential':str(E),'trace_shift':'a(x)^2/2',
     'integral_a_squared':integ,'predicted_logarithmic_coefficient':pred,
     'regulator_results':rows,'logarithmic_slopes':slopes,
     'dense_versus_banded_check':dense_check,
     'scope':'Matched finite Gaussian vacuum spectrum and exact operator reduction; not a nonlinear/full-CAR quantum stress or regulator-independent finite cost.'}
(ROOT/'VACUUM_CHECK.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
