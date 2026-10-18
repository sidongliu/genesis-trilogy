"""Independent symbolic audit of the local retained-state Ward reduction."""
import json
import sympy as s

t,x=s.symbols('t x', real=True)
gamma=s.symbols('gamma',positive=True)
u=s.Function('u')(t,x)
w=s.Function('w')(t,x)
state=s.Function('state')(t,x)
dtw=-u*s.diff(w,x)-s.diff(u,x)*w-s.diff(u,x,2)
dta=-u*s.diff(state,x)-2*s.diff(u,x)*state
B=s.diff(w,x)-w**2/2
T=state-gamma*B
rules={s.diff(w,t,x):s.diff(dtw,x),s.diff(w,t):dtw,s.diff(state,t):dta}
res=s.diff(T,t)+u*s.diff(T,x)+2*s.diff(u,x)*T-gamma*s.diff(u,x,3)
assert s.simplify(res.subs(rules))==0
connection_res=s.diff(B,t)+u*s.diff(B,x)+2*s.diff(u,x)*B+s.diff(u,x,3)
assert s.simplify(connection_res.subs(rules))==0

f=s.Function('f')(t,x)
fx=s.diff(f,x)
f_t=-u*fx
wf=s.diff(f,x,2)/fx
flow_rules={s.diff(f,t,x,2):s.diff(f_t,x,2),
            s.diff(f,t,x):s.diff(f_t,x),s.diff(f,t):f_t}
flow_res=s.diff(wf,t)+u*s.diff(wf,x)+s.diff(u,x)*wf+s.diff(u,x,2)
assert s.simplify(flow_res.subs(flow_rules))==0

initial=s.Function('T0')
af=fx**2*initial(f)
actual_res=s.diff(af,t)+u*s.diff(af,x)+2*s.diff(u,x)*af
assert s.simplify(actual_res.subs(flow_rules))==0

# Adding the transported state mean creates no new principal coupling:
# its source depends on q_x, which is already a first-order state variable.
mass,stiff,coupling,h,sign=s.symbols('mass stiff coupling h sign',nonzero=True,real=True)
Am=s.Matrix([[0,-stiff/mass,-coupling/mass],
             [-1,0,0],[0,gamma*sign*coupling,sign*h]])
Hm=s.Matrix([[mass,0,0],[0,stiff,coupling],[0,coupling,h/gamma]])
full=s.diag(Am,sign*h)
sym=s.diag(Hm,1)
assert s.simplify(sym*full-(sym*full).T)==s.zeros(4)

print(json.dumps(dict(
    exact_local_Ward_identity=True,
    exact_Schwarzian_connection_transport=True,
    actual_backward_characteristic_connection=True,
    actual_state_transport_formula=True,
    appended_state_transport_principal_symmetric=True,
    reconstructed_stress='A - partial_x Z + Z^2/(2 gamma), Z=gamma w',
    scope='Bulk local algebra/principal audit. Moving walls, full gates, thermal accuracy and physical quantum local-state DOD not proved by this script.'
),indent=2))
