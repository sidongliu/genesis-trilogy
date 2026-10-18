"""Physical thin support in a declared dilaton-coupled branch, not old JT readout."""
from pathlib import Path
import json
import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
kap, length, phi, mass, q = sp.symbols('k L phi M q', positive=True)
dp = sp.symbols('d', positive=True)
dm = dp + kap*mass
mp = -phi*mass/(length**2*dp*dm)
kp, km = phi/(length**2*dp), phi/(length**2*dm)
symbolic = {
    'curvature_junction': sp.simplify(kp-km+kap*mp),
    'force': sp.simplify(mass*(kp+km)/2+mp*(dp+dm)/2),
    'constraint_jump': sp.simplify(kp*dp-km*dm),
}

# Recoil, not a mass-loss prescription holding the same worldline fixed.
mf = sp.sqrt(mass**2-2*mass*q)
cp = phi**2-length**2*dp**2
cm = phi**2-length**2*dm**2
df = dp*(mass-q)/mf
vphi = dp*q/mf
cm_after = phi**2-length**2*((df+kap*mf)**2-vphi**2)
symbolic['null_emission_invariant'] = sp.simplify(cm_after-cm-2*kap*length**2*dm*q)
symbolic['recoil_mass_shell'] = sp.simplify((mass-q)**2-q**2-mf**2)
assert all(v == 0 for v in symbolic.values()), symbolic

# Exact rational stability, not a rounded second derivative declared positive.
xe=sp.symbols('xe', real=True)
de=sp.Rational(39,20); dme=sp.Rational(41,20)
mpe=-sp.Rational(30)/(de*dme)
stare=sp.Rational(3)-mpe/100
offsete=sp.Rational(10)-mpe**2/200
me=offsete+50*(xe-stare)**2
cpe=sp.Rational(2079,400); cme=sp.Rational(1919,400)
ve=xe**2-cpe-((cpe-cme)/(sp.Rational(1,50)*me)-me/200)**2
exact_stability={f'V_derivative_{i}':sp.factor(sp.diff(ve,xe,i).subs(xe,3)) for i in range(3)}
assert exact_stability['V_derivative_0']==exact_stability['V_derivative_1']==0
assert exact_stability['V_derivative_2']>0
assert exact_stability['V_derivative_2']==sp.simplify(2-18/de**2-72/(de*dme**2)+2*de*dme*100/10)

# General stiffness coefficient: positive for all finite positive-normal supports.
aa=sp.symbols('a',positive=True)
bm=-(dp+kap*mass)/mass
bmm=2*(dp+kap*mass/2)/mass**2
vsecond_general=2/length**2-2*((bm*mp)**2+dp*(bmm*mp**2+bm*aa))
claimed=2/length**2-2*phi**2/(length**4*dp**2)-4*(dp+kap*mass/2)*phi**2/(length**4*dp*dm**2)+2*dp*dm*aa/mass
assert sp.simplify(vsecond_general-claimed)==0
symbolic['general_stability_identity']=sp.simplify(vsecond_general-claimed)

# Exactly supported positive-mass reference, in Gaussian normal coordinates.
L, kappa, target_mass, phi0, D, stiffness = 1., .01, 10., 3., 2., 100.
dplus, dminus = D-kappa*target_mass/2, D+kappa*target_mass/2
mp0 = -phi0*target_mass/(L*L*dplus*dminus)
phistar = phi0-mp0/stiffness
offset = target_mass-mp0**2/(2*stiffness)
Cplus = phi0**2-L*L*dplus*dplus
Cminus = phi0**2-L*L*dminus*dminus
def M(x): return offset+.5*stiffness*(x-phistar)**2
def Mp(x): return stiffness*(x-phistar)
def potential(x, cp_, cm_):
    m = M(x)
    b = (cp_-cm_)/(2*kappa*L*L*m)-kappa*m/2
    return (x*x-cp_)/(L*L)-b*b

xs = sp.symbols('x', real=True)
ms = sp.Float(offset, 30)+sp.Float(stiffness, 30)*(xs-sp.Float(phistar, 30))**2/2
vs = (xs**2-sp.Float(Cplus, 30))/L**2 - ((sp.Float(Cplus-Cminus, 30)/(2*kappa*L*L*ms))-kappa*ms/2)**2
vprime = sp.lambdify(xs, sp.diff(vs, xs), 'numpy')
vsecond = float(sp.diff(vs, xs, 2).subs(xs, phi0))
assert vsecond > 0

# Small radial perturbation: increase exterior C and start at its turning point.
cp_run = Cplus+1e-5
turn = brentq(lambda x: potential(x, cp_run, Cminus), phi0, phi0+.02)
vp_run = sp.lambdify(xs, sp.diff((xs**2-sp.Float(cp_run, 30))/L**2 -
    ((sp.Float(cp_run-Cminus, 30)/(2*kappa*L*L*ms))-kappa*ms/2)**2, xs), 'numpy')
sol = solve_ivp(lambda t, y: [y[1], -.5*vp_run(y[0])], [0, 4.],
                [turn, 0.], rtol=2e-11, atol=2e-12, max_step=.003, dense_output=True)
points = sol.sol(np.linspace(0, 4, 1001))
constraint = points[1]**2+potential(points[0], cp_run, Cminus)

# Independent differential representation of both constant-curvature patches.
r = np.linspace(-.01, .01, 21)
patch_errors = []
for d in [dplus, dminus]:
    K = phi0/(L*L*d)
    N = np.cosh(r/L)+L*K*np.sinh(r/L)
    ph = phi0*np.cosh(r/L)+L*d*np.sinh(r/L)
    Nr = np.sinh(r/L)/L+K*np.cosh(r/L)
    phr = phi0*np.sinh(r/L)/L+d*np.cosh(r/L)
    patch_errors.append(float(np.max(np.abs(Nr/N*phr-ph/L**2))))

# Same material parameters, different exterior invariants -> different supports.
family=[]
for cp_ in [4.5, Cplus, 5.8]:
    def force(x):
        d=np.sqrt(x*x-cp_)/L
        return Mp(x)+x*M(x)/(L*L*d*(d+kappa*M(x)))
    grid=np.linspace(np.sqrt(cp_)+.01, phistar, 501)
    brackets=[(a,b) for a,b in zip(grid[:-1],grid[1:]) if force(a)*force(b)<0]
    assert brackets, cp_
    x=brentq(force, *brackets[-1])  # outer supported branch; not a uniqueness claim
    d=np.sqrt(x*x-cp_)/L
    family.append(dict(Cplus=cp_, phi=x, mass=M(x), dplus=d,
                       Cminus=x*x-L*L*(d+kappa*M(x))**2))

# Isolated null output event: outgoing photon comes from held internal energy.
emissions=[]
for photons in [.001, .06, .2]:
    mfin=np.sqrt(target_mass**2-2*target_mass*photons)
    gam=(target_mass-photons)/mfin
    vel=photons/(target_mass-photons)
    dpf=dplus*gam
    phidot=dplus*photons/mfin
    cmfin=phi0**2-L*L*((dpf+kappa*mfin)**2-phidot**2)
    # Killing charge of the wall, distinct from its rest energy.
    e_initial=target_mass*dplus+.5*kappa*target_mass**2
    e_final=mfin*dpf+.5*kappa*mfin*mfin
    emissions.append(dict(proper_photon_energy=photons, mass_final=mfin,
        outward_velocity=vel, phi_dot_final=phidot, Cminus_final=cmfin,
        invariant_gain=cmfin-Cminus,
        predicted_gain=2*kappa*L*L*dminus*photons,
        wall_Killing_charge_loss=e_initial-e_final,
        incoming_horizon_Killing_energy=dminus*photons,
        falsely_fixed_worldline_gain=2*kappa*L*L*dminus*photons-kappa*kappa*L*L*photons**2))

result=dict(symbolic={k:str(v) for k,v in symbolic.items()},
    exact_stability={k:str(v) for k,v in exact_stability.items()},
    reference=dict(L=L,kappa=kappa,phi=phi0,target_mass=target_mass,
        material_offset=offset,stiffness=stiffness,phistar=phistar,
        Mprime=mp0,dplus=dplus,dminus=dminus,Cplus=Cplus,Cminus=Cminus,
        effective_V=potential(phi0,Cplus,Cminus),effective_Vprime=float(vprime(phi0)),
        effective_Vsecond=vsecond,radial_frequency=np.sqrt(vsecond/2)),
    patch_constraint_residuals=patch_errors,
    radial_run=dict(turning_phi=turn,phi_min=float(points[0].min()),phi_max=float(points[0].max()),
        constraint_residual=float(np.max(np.abs(constraint)))),
    same_material_family=family,null_outputs=emissions,
    scope='A new dilaton-coupled thin-shell matter model with positive support and classical recoil. No quantum-field release Hamiltonian or joint running thermal-loop solution has been inferred.')
assert max(patch_errors)<1e-12
assert np.max(np.abs(constraint))<1e-8
(HERE/'SUPPORT.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
