"""Exact local Virasoro reduction; immutable bulk audit supplies one 18x18 block."""
import contextlib
import io
import json
from pathlib import Path
import runpy

import numpy as np
import sympy as s

t, x = s.symbols('t x', real=True)
gamma = s.symbols('gamma', positive=True)
u, w, aa, f = [s.Function(z)(t, x) for z in ('u', 'w', 'A', 'f')]
D = lambda z: s.diff(z, t) + u*s.diff(z, x)
wt = -u*s.diff(w, x)-s.diff(u, x)*w-s.diff(u, x, 2)
at = -u*s.diff(aa, x)-2*s.diff(u, x)*aa
subs_w = {s.diff(w, t): wt,
          s.diff(w, t, x): s.diff(wt, x)}
B = s.diff(w, x)-w*w/2
resB = D(B)+2*s.diff(u, x)*B+s.diff(u, x, 3)
assert s.expand(resB.subs(subs_w, simultaneous=True)) == 0
T = aa-gamma*B
resT = D(T)+2*s.diff(u, x)*T-gamma*s.diff(u, x, 3)
assert s.expand(resT.subs({**subs_w, s.diff(aa, t): at}, simultaneous=True)) == 0

# Inverse flow f; no spatial inverse operator is introduced.
ft = -u*s.diff(f, x)
flow_subs = {s.diff(f, t): ft,
             s.diff(f, t, x): s.diff(ft, x),
             s.diff(f, t, x, 2): s.diff(ft, x, 2)}
wf = s.diff(f, x, 2)/s.diff(f, x)
assert s.factor((D(wf)+s.diff(u,x)*wf+s.diff(u,x,2)).subs(flow_subs, simultaneous=True)) == 0
T0 = s.Function('T0')
af = s.diff(f, x)**2*T0(f)
assert s.factor((D(af)+2*s.diff(u,x)*af).subs(flow_subs, simultaneous=True)) == 0
Sf = s.diff(f, x, 3)/s.diff(f, x)-s.Rational(3,2)*(s.diff(f,x,2)/s.diff(f,x))**2
assert s.factor(s.diff(wf,x)-wf*wf/2-Sf) == 0

# Local principal/remainder split for arbitrary two-field h.
sig = s.symbols('sigma', real=True)
q1, q2, Q1, Q2, Q1x, Q2x, Z, Ax = s.symbols('q1 q2 Q1 Q2 Q1x Q2x Z Ax')
h = s.Function('h')(q1, q2)
Q = s.Matrix([Q1,Q2]); Qx=s.Matrix([Q1x,Q2x])
g=s.Matrix([s.diff(h,q1),s.diff(h,q2)])
hxx=(g.T*Qx)[0]+(Q.T*s.hessian(h,(q1,q2))*Q)[0]
rhsZ=-sig*(g.T*Q)[0]*Z-gamma*sig*hxx
remZ=-sig*(g.T*Q)[0]*Z-gamma*sig*(Q.T*s.hessian(h,(q1,q2))*Q)[0]
assert s.expand(rhsZ+gamma*sig*(g.T*Qx)[0]-remZ)==0
assert s.diff(-2*sig*(g.T*Q)[0]*aa, Q1x)==0
assert s.diff(-2*sig*(g.T*Q)[0]*aa, Q2x)==0

# Reuse the frozen 27-point audit; add NO new parameter mesh.
parent=Path(__file__).resolve().parents[1]/'check_nonlinear_principal.py'
with contextlib.redirect_stdout(io.StringIO()):
    audit=runpy.run_path(str(parent))
Af=audit['Af']; Hf=audit['Hf']; blocks=audit['blocks']; nA=len(blocks)
assert Af.shape==(18,18) and nA==10
vel=np.array([sg*hh for sg,hh,gh,ga in blocks])
Alocal=np.block([[Af,np.zeros((18,nA))],[np.zeros((nA,18)),np.diag(vel)]])
Hlocal=np.block([[Hf,np.zeros((18,nA))],[np.zeros((nA,18)),np.eye(nA)]])
assert np.max(np.abs(Hlocal@Alocal-(Hlocal@Alocal).T))<1e-9
assert np.linalg.eigvalsh(Hlocal).min()>0
assert np.max(np.abs(vel))<1
for lam in (-1,1):
    core=np.zeros(18)
    core[1]=-1;core[3]=lam;core[14]=-lam;core[15]=1
    for jj,(sg,hh,gh,ga) in enumerate(blocks,start=4):
        core[jj]=ga*sg*gh[1]*lam/(lam-sg*hh)
    lifted=np.concatenate([core,np.zeros(nA)])
    assert np.max(np.abs(Alocal@lifted-lam*lifted))<1e-10
    assert abs(audit['L']@core[:16])<1e-10
print(json.dumps(dict(
    exact_B_Ward=True, exact_T_Ward=True, inverse_flow_w=True,
    transported_initial_stress=True, exact_Schwarzian=True,
    exact_local_remainders=True, retained_chiralities=nA,
    full_core_variables=Alocal.shape[0], new_parameter_mesh=False,
    augmented_symmetry_residual=float(np.max(np.abs(Hlocal@Alocal-(Hlocal@Alocal).T))),
    augmented_H_min=float(np.linalg.eigvalsh(Hlocal).min()),
    appended_transport_max_speed=float(np.max(np.abs(vel)))
),indent=2))
