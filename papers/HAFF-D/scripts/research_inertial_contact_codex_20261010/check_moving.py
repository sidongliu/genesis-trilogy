"""Same-action mechanical radiation and two outgoing JT regions.

Classical scalar branch. No Gibbs reservoir or finite quantum clock inferred.
"""
from pathlib import Path
import json, math
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

HERE=Path(__file__).resolve().parent
kap=.01;L=1.;gamma=1/(2*math.pi);E0=.95;eps=.02;lam=.02
I,J,k,K=10.,20.,1.,.1
phi0=3.;M0=10.;D=2.;stiff=100.
bp0=D-kap*M0/2;bm0=D+kap*M0/2
cp0=phi0**2-bp0**2;cm0=phi0**2-bm0**2
A0=-phi0*M0/(bp0*bm0);star=phi0-A0/stiff
rest=M0-A0*A0/(2*stiff)-E0-eps

def U(phi):return stiff*(phi-star)**2/2
def Up(phi):return stiff*(phi-star)
def energy(th,y,v,vy):return I*v*v/2+J*vy*vy/2+k*(th-y)**2/2+K*y*y/2

def solve(A,method='DOP853'):
    # theta,y,v,vy,phi,w,Cplus,Cminus,uplus,vminus,eta,phase,export
    initial=[0.,A,0.,math.sqrt(2*(E0-.55*A*A)/J),phi0,0.,cp0,cm0,0.,0.,0.,0.,0.]
    def rhs(t,z):
        th,y,v,vy,phi,w,cp,cm,uu,vv,eta,phase,export=z
        e=energy(th,y,v,vy);M=rest+U(phi)+eps+e
        bp=math.sqrt(w*w+phi*phi-cp);bm=math.sqrt(w*w+phi*phi-cm)
        P=gamma*v*v/2
        return [v,vy,(-k*(th-y)-gamma*v)/I,(-k*(y-th)-K*y)/J,
            w,(bp*P-bm*P-Up(phi)*bp*bm)/M-phi,-2*kap*P*(bp+w),2*kap*P*(bm-w),
            1/(bp+w),1/(bm-w),math.sqrt(cm)/(bm-w),phi-phi0,2*P]
    sol=solve_ivp(rhs,[0.,80.],initial,method=method,rtol=3e-11,atol=2e-12,
                  dense_output=True,max_step=.03)
    assert sol.success,sol.message
    ts=np.linspace(0,80,1601);z=sol.sol(ts)
    th,y,v,vy,phi,w,cp,cm,uu,vv,eta,phase,export=z
    e=energy(th,y,v,vy);M=rest+U(phi)+eps+e
    bp=np.sqrt(w*w+phi*phi-cp);bm=np.sqrt(w*w+phi*phi-cm)
    junction=bm-bp-kap*M
    assert M.min()>0 and e.min()>0 and (phi-np.sqrt(cm)).min()>0
    assert (bp+w).min()>0 and (bm-w).min()>0
    assert np.max(abs(junction))<2e-8
    assert np.max(abs(e+export-E0))<2e-9
    positive_margin=eps-lam*np.max(abs(phi-phi0));assert positive_margin>0
    py=(1+np.sin(2*lam*phase[-1]))/2
    return dict(record_y=A,initial_y_velocity=initial[3],method=method,proper_window=80.,
        final=list(z[:,-1]),mechanical_energy_end=float(e[-1]),radiated_energy=float(export[-1]),
        initial_total_mass=M0,rest_mass=rest,minimum_total_mass=float(M.min()),minimum_reserve=float(e.min()),
        minimum_exterior=float((phi-np.sqrt(cm)).min()),junction_residual=float(np.max(abs(junction))),
        mechanical_field_energy_residual=float(np.max(abs(e+export-E0))),
        Cplus_change=float(cp[-1]-cp0),Cminus_change=float(cm[-1]-cm0),
        eta_end=float(eta[-1]),horizon_entropy_change=float(2*math.pi*(math.sqrt(cm[-1])-math.sqrt(cm0))/kap),
        probe_positive_margin=float(positive_margin),Yplus_probability=float(py),
        scope='One covariant classical scalar/mechanical action and a mean unitary probe; no quantum thermal factory or physical clock renewal')

def ward_check():
    b,m,w,pplus,pminus,A,kk,phi,LL=sp.symbols('b m w pp pm A kk phi LL',positive=True)
    bn=b+kk*m
    a=(b*pminus-bn*pplus-A*b*bn)/m
    md=A*w-pplus-pminus
    bp_dot=w*(a+kk*pplus)/b+kk*pplus
    bm_dot=w*(a+kk*pminus)/bn-kk*pminus
    identities=dict(junction=sp.factor(bm_dot-bp_dot-kk*md),
        normal=sp.factor(m*((a+kk*pplus)/b+(a+kk*pminus)/bn)/2+A*(b+bn)/2-(pminus-pplus)),
        curvature_jump=sp.factor((a+kk*pplus)/b-(a+kk*pminus)/bn+kk*A))
    assert all(v==0 for v in identities.values()),identities
    return {k:str(v) for k,v in identities.items()}

if __name__=='__main__':
    assert not (HERE/'FREEZE.sha256').exists()
    r=[solve(A) for A in [.5,1.3]];alt=[solve(A,'Radau') for A in [.5,1.3]]
    error=max(max(abs(np.array(a['final'])-b['final'])) for a,b in zip(r,alt))
    assert error<1e-7
    out=dict(symbolic=ward_check(),branches=r,alternate_integrator_maximum_difference=float(error),
        actual_probe_TV=abs(r[0]['Yplus_probability']-r[1]['Yplus_probability']),
        initial_geometry_identical=True,initial_mechanical_energy_identical=True,
        caveat='classical same-action branch, not a quantum fermion model or maintained KMS apparatus')
    (HERE/'MOVING.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
