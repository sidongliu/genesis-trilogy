"""Independent differential audit of the exact optical ADM conversion.

The canonical E/P equations are substituted, not assumed to be covariant.
This checks both full nonlinear conservation equations in the interior.
"""
import json
import sympy as s

t,x=s.symbols('t x',real=True)
ga=s.symbols('gamma',real=True)
N=s.Function('N')(t,x)
b=s.Function('beta')(t,x)
E=s.Function('E')(t,x)
P=s.Function('P')(t,x)
dt=lambda f:s.diff(f,t)-b*s.diff(f,x)
k=s.diff(b,x)/N
R=-2*(s.diff(N,x,2)+dt(k)-N*k*k)/N
Et=b*s.diff(E,x)-N*s.diff(P,x)-2*s.diff(N,x)*P+2*s.diff(b,x)*E-2*ga*s.diff(b,x,3)
Pt=b*s.diff(P,x)-N*s.diff(E,x)-2*s.diff(N,x)*E+2*s.diff(b,x)*P+2*ga*s.diff(N,x,3)
Ec=E-ga*k*k
Pc=P+2*ga*s.diff(k,x)
Sc=Ec+ga*R
energy=dt(Ec)+N*s.diff(Pc,x)+2*s.diff(N,x)*Pc-s.diff(b,x)*(Ec+Sc)
momentum=dt(Pc)+N*s.diff(Sc,x)+s.diff(N,x)*(Ec+Sc)-2*s.diff(b,x)*Pc
res=[]
for name,e in [('energy',energy),('momentum',momentum)]:
    r=s.simplify(e.subs({s.diff(E,t):Et,s.diff(P,t):Pt}).doit())
    assert r==0,(name,r)
    res.append(name)

# First-jet local functional: CT plus Weyl cocycle after integration by
# parts.  Boundary terms are NOT asserted zero at a physical wall.
w=s.Function('omega')(t,x)
local=ga*(-(dt(w)-s.diff(b,x))**2/N
          +N*s.diff(w,x)**2+2*s.diff(w,x)*s.diff(N,x))
euler_w=-s.diff(s.diff(local,s.diff(w,t)),t)-s.diff(s.diff(local,s.diff(w,x)),x)
box_w=(s.diff(-dt(w)/N,t)+s.diff(b*dt(w)/N+N*s.diff(w,x),x))/N
assert s.simplify(euler_w-ga*N*(R-2*box_w))==0

# Exact lapse/shift from the optical metric, not a guessed ADM profile.
v,eta,rho=s.symbols('v eta rho',real=True)
d=s.cosh(eta)**2-v*v*s.sinh(eta)**2
nn=v/d
bb=(v*v-1)*s.sinh(eta)*s.cosh(eta)/d
adm=s.exp(2*rho)*d*s.Matrix([[-nn*nn+bb*bb,bb],[bb,1]])
u=s.exp(rho)*s.Matrix([-s.cosh(eta),s.sinh(eta)])
w=s.exp(rho)*s.Matrix([-s.sinh(eta),s.cosh(eta)])
actual=-v*v*u*u.T+w*w.T
assert (adm-actual).applyfunc(s.simplify)==s.zeros(2)

print(json.dumps({
    'exact_adm_metric_identity':True,
    'nonlinear_covariant_conservation_zero_residuals':res,
    'first_jet_local_conversion_weyl_trace':True,
    'conversion':{'energy':'E-gamma*(beta_x/N)^2',
                  'momentum':'P+2*gamma*partial_x(beta_x/N)',
                  'stress':'E_cov+gamma*R_ADM'},
    'scope':'Interior algebra only. No moving boundary theorem or actual-state existence asserted.'
},indent=2))
