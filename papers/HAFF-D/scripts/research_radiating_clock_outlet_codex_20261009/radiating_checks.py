"""Radiating material junction and a source-state/clock-consistent finite window."""
from pathlib import Path
import json
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
HERE=Path(__file__).resolve().parent
L,k,M,b,w,A,Pi,Po=sp.symbols('L k M b w A Pi Po',positive=True)
bm=b+k*M
massdot=A*w+Pi-Po
bdot=w*(Po-Pi-A*bm)/M-k*Pi
cpdot=2*k*L**2*Pi*(b-w)
cm_from_cp=cpdot-2*k*L**2*(massdot*b+M*bdot+k*M*massdot)
identities={'inner_charge':sp.factor(cm_from_cp-2*k*L**2*Po*(bm-w)),
    'normal_force':sp.factor(M*((bdot+k*Pi)/w)+A*bm-(Po-Pi))}
assert all(x==0 for x in identities.values())

# A metric coordinate transform, not an anomalous transformation of physical T.
# ds²=-rho²du²/L²+2du drho, u=f(v), rho=Phi/f'-L²f''/f'².
fp,fpp,fppp=sp.symbols('fp fpp fppp',nonzero=True)
constant= -L**2*(fpp/fp)**2+2*L**2*(-fppp/fp+2*(fpp/fp)**2)
identities['projective_coordinate']=sp.factor(constant+2*L**2*(fppp/fp-sp.Rational(3,2)*(fpp/fp)**2))

c,R,d,dprime,q,kap=sp.symbols('c R d dprime q kap',positive=True)
a=kap*c/(24*sp.pi)
dp=(kap*q-R*d)/a-d*d/2
# Actual output KMS at pi*c*T_out²/12=c/(48pi)+q.
Feta=q-c*(dp+d*d/2)/(24*sp.pi)
identities['source_clock']=sp.factor(Feta-R*d/kap)
assert all(x==0 for x in identities.values())

length=1.;kappa=.01;central=1.;phi0=3.;M0=10.;D=2.;stiffness=100.
dplus=D-kappa*M0/2;dminus=D+kappa*M0/2
Cp0=phi0*phi0-dplus*dplus
Cm0=phi0*phi0-dminus*dminus
R0=np.sqrt(Cm0)
Mphi0=-phi0*M0/(dplus*dminus)
phistar=phi0-Mphi0/stiffness
offset=M0-Mphi0*Mphi0/(2*stiffness)
energy0=2.34;rest=offset-energy0
small_a=kappa*central/(24*np.pi)
def U(phi):return .5*stiffness*(phi-phistar)**2
def Up(phi):return stiffness*(phi-phistar)

def thermal_run(qheat,proper_end=80.):
    # eta coordinates: phi, proper velocity, usable core energy, R, delta,
    # proper clock, integrated (Phi-3) dproper, integral delta².
    def rhs(eta,y):
        phi,vel,energy,r,delta,proper,phase,di=y
        mass=rest+U(phi)+energy
        bp=np.sqrt(vel*vel+phi*phi-Cp0)
        bn=bp+kappa*mass
        z=(bn-vel)/r
        rd=r*delta
        power=(rd/kappa)/(z*z)
        acc=(bp*power-Up(phi)*bp*bn)/mass-phi
        return [z*vel,z*acc,-z*power,rd,
            (kappa*qheat-r*delta)/small_a-delta*delta/2,z,
            z*(phi-phi0),delta*delta]
    def stop(eta,y):return y[5]-proper_end
    stop.terminal=True;stop.direction=1
    y0=[phi0,0.,energy0,R0,kappa*qheat/R0,0.,0.,0.]
    sol=solve_ivp(rhs,[0.,200.],y0,method='Radau',events=stop,
        rtol=3e-10,atol=2e-12,max_step=.15,dense_output=True)
    assert sol.success and len(sol.t_events[0])==1,sol.message
    end=sol.t[-1];grid=np.linspace(0,end,2001);ys=sol.sol(grid)
    phi,vel,energy,r,delta,proper,phase,di=ys
    mass=rest+U(phi)+energy
    bp=np.sqrt(vel*vel+phi*phi-Cp0);bn=bp+kappa*mass;z=(bn-vel)/r
    rprime=r*delta
    dprime=(kappa*qheat-rprime)/small_a-delta*delta/2
    ref=-central*(dprime+delta*delta/2)/(24*np.pi)
    p_out=(rprime/kappa)/(z*z)
    cmj=phi*phi-(bn*bn-vel*vel)
    entropy=2*np.pi*(r[-1]-R0)/kappa
    correction=-central*(delta[-1]-y0[4])/12-central*di[-1]/24
    assert np.max(np.abs(cmj-r*r))<2e-8
    assert abs(entropy-2*np.pi*qheat*end-correction)<2e-8
    assert energy.min()>0 and phi.min()>r.max()
    assert np.all(delta>=kappa*qheat/(2*r)-1e-12)
    assert np.all(delta<=2*kappa*qheat/r+1e-12)
    assert di[-1]<=8*kappa*qheat/R0
    Tout=np.sqrt(1/(4*np.pi*np.pi)+12*qheat/(np.pi*central))
    export_entropy=np.pi*central*(Tout-1/(2*np.pi))/6
    # A real probe term lambda(Phi-3)Z, initial X+, mean Z=0.
    sensing=.02;probe_offset=.02
    assert probe_offset>sensing*np.max(np.abs(phi-phi0))
    py=(1+np.sin(2*sensing*phase[-1]))/2
    return dict(q_charged_eta=qheat,Tout=Tout,Tref=1/(2*np.pi),
        entropy_current=export_entropy,channel_floor_residual=2*np.pi*qheat-export_entropy-6*export_entropy**2/central,
        eta_end=end,proper_end=proper[-1],Phi_end=phi[-1],Phi_min=float(phi.min()),Phi_max=float(phi.max()),
        mass_end=mass[-1],core_energy_end=energy[-1],R_end=r[-1],z_range=[float(z.min()),float(z.max())],
        mass_junction_residual=float(np.max(np.abs(cmj-r*r))),
        horizon_entropy_growth=entropy,charged_heat_horizon=2*np.pi*qheat*end,
        clock_reference_correction=correction,reference_flux_range=[float(ref.min()),float(ref.max())],
        total_source_power_range=[float(p_out.min()),float(p_out.max())],
        delta_square_integral=di[-1],global_bound=8*kappa*qheat/R0,
        sensor_integral=phase[-1],sensor_probability_Yplus=py,probe_lambda=sensing,probe_positive_offset=probe_offset,
        scope='Mean material action, supplied actual outgoing KMS state, finite mass reserve; no local preparation or complete terminal read apparatus inferred.')

def two_stream():
    def flux(t):return .0005,.003*(1+.2*np.sin(.1*t))
    # phi, velocity, internal energy, Cplus, Cminus, interior EF coordinate.
    def rhs(t,y):
        phi,vel,energy,cp,cm,ef=y;mass=rest+U(phi)+energy
        bp=np.sqrt(vel*vel+phi*phi-cp);bn=np.sqrt(vel*vel+phi*phi-cm)
        pin,pout=flux(t)
        acc=(bp*pout-bn*pin-Up(phi)*bp*bn)/mass-phi
        return [vel,acc,pin-pout,2*kappa*pin*(bp-vel),2*kappa*pout*(bn-vel),1/(bn-vel)]
    sol=solve_ivp(rhs,[0,80],[phi0,0,energy0,Cp0,Cm0,0],rtol=1e-10,atol=1e-12,max_step=.015,dense_output=True)
    yy=sol.sol(np.linspace(0,80,1601));phi,vel,energy,cp,cm,ef=yy
    mass=rest+U(phi)+energy
    defect=np.sqrt(vel*vel+phi*phi-cm)-np.sqrt(vel*vel+phi*phi-cp)-kappa*mass
    assert np.max(abs(defect))<2e-9
    return dict(junction_residual=float(np.max(abs(defect))),final=yy[:,-1].tolist(),
        scope='Two classical prescribed positive streams; consistency test, not microscopic source construction.')

runs=[thermal_run(q) for q in [.005,.01,.02]]
assert all(abs(x['channel_floor_residual'])<1e-14 for x in runs)
result=dict(symbolic={k:str(v) for k,v in identities.items()},two_stream=two_stream(),thermal_runs=runs,
    sensor_distinguishing_TV=abs(runs[-1]['sensor_probability_Yplus']-runs[1]['sensor_probability_Yplus']),
    exact_reference_budget='DeltaS = 2pi*q*Deltaeta - c*Deltadelta/12 - c*integral(delta²)/24',
    scope='State-clock-source consistency and a positive finite moving mean support; not the microscopic clock/battery/local CFT apparatus conjecture.')
(HERE/'RADIATING.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
