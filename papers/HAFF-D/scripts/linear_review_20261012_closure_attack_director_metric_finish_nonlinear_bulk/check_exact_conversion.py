"""Exact nonlinear optical ADM normal-order conversion. Interior only."""
import json
import sympy as s

t,x=s.symbols('t x', real=True)
ga=s.symbols('gamma', real=True)
N=s.Function('N')(t,x); b=s.Function('beta')(t,x)
w=s.Function('omega')(t,x); E=s.Function('E')(t,x); P=s.Function('P')(t,x)
dt=lambda f:s.diff(f,t)-b*s.diff(f,x)
k=s.diff(b,x)/N
R=-2*(s.diff(N,x,2)+dt(k)-N*k*k)/N
Et=b*s.diff(E,x)-N*s.diff(P,x)-2*s.diff(N,x)*P+2*s.diff(b,x)*E-2*ga*s.diff(b,x,3)
Pt=b*s.diff(P,x)-N*s.diff(E,x)-2*s.diff(N,x)*E+2*s.diff(b,x)*P+2*ga*s.diff(N,x,3)
Ec=E-ga*k*k; Pc=P+2*ga*s.diff(k,x); Sc=Ec+ga*R
energy=dt(Ec)+N*s.diff(Pc,x)+2*s.diff(N,x)*Pc-s.diff(b,x)*(Ec+Sc)
momentum=dt(Pc)+N*s.diff(Sc,x)+s.diff(N,x)*(Ec+Sc)-2*s.diff(b,x)*Pc
for f in (energy,momentum):
    assert s.simplify(f.subs({s.diff(E,t):Et,s.diff(P,t):Pt}).doit())==0

A=dt(w)-s.diff(b,x)
L=ga*(-A*A/N+N*s.diff(w,x)**2+2*s.diff(N,x)*s.diff(w,x))
expanded=ga*(-s.diff(b,x)**2/N+N*w*R-dt(w)**2/N+N*s.diff(w,x)**2)
boundary=-2*ga*(s.diff(w*s.diff(N,x),x)+s.diff(w*k,t)-s.diff(w*b*k,x))
assert s.simplify(expanded-L-boundary)==0
el=lambda q:s.diff(L,q)-s.diff(s.diff(L,s.diff(q,t)),t)-s.diff(s.diff(L,s.diff(q,x)),x)
EN=ga*(A*A/N**2+s.diff(w,x)**2-2*s.diff(w,x,2))
Eb=2*ga*(A*s.diff(w,x)/N-s.diff(A/N,x))
Ew=2*ga*(s.diff(A/N,t)-s.diff(b*A/N+N*s.diff(w,x)+s.diff(N,x),x))
for q,f in ((N,EN),(b,Eb),(w,Ew)):
    assert s.simplify(el(q)-f)==0
# sqrt(-g_hat) box_hat omega in divergence form.
Nboxw=-s.diff(dt(w)/N,t)+s.diff(b*dt(w)/N+N*s.diff(w,x),x)
assert s.simplify(Ew-ga*(N*R-2*Nboxw))==0

# The full field substitution reproduces the previous frozen bulk block.
eps=s.symbols('eps', real=True)
v=s.symbols('v', positive=True)
eta=s.Function('eta')(t,x); rho=s.Function('rho')(t,x); dv=s.Function('dv')(t,x)
d=1-v*v
L2=ga*(-(s.diff(rho,t)+d*s.diff(eta,x))**2/v
       +v*s.diff(rho,x)**2+2*s.diff(dv,x)*s.diff(rho,x))
EL2=lambda q:s.diff(L2,q)-s.diff(s.diff(L2,s.diff(q,t)),t)-s.diff(s.diff(L2,s.diff(q,x)),x)
assert s.simplify(EL2(eta)-2*ga*d/v*(d*s.diff(eta,x,2)+s.diff(rho,t,x)))==0
assert s.simplify(EL2(dv)+2*ga*s.diff(rho,x,2))==0
assert s.simplify(EL2(rho)-2*ga/v*(s.diff(rho,t,2)-v*v*s.diff(rho,x,2)+d*s.diff(eta,t,x)-v*s.diff(dv,x,2)))==0

print(json.dumps(dict(exact_nonlinear_unit_spatial_covariance=True,
    exact_first_jet_conversion_and_boundary_term=True,
    exact_lapse_shift_weyl_EL=True,exact_Weyl_trace=True,
    exact_previous_frozen_forces_and_trace=True,
    all_functions_are_arbitrary_t_x=True,
    scope='Algebra audit. Sobolev proof and actual-state identification in DERIVATION.md.'),indent=2))
