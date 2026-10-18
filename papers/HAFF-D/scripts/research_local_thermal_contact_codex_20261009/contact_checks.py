"""Known local CAR defect, thermal entropy and source-clock checks.
No replacement by fresh channels and no claim of microscopic moving-wall closure.
"""
from pathlib import Path
import json,math
import numpy as np
from scipy.integrate import quad,solve_ivp
from scipy.special import expit,xlogy
from scipy.linalg import expm
HERE=Path(__file__).resolve().parent
TH=1/(2*math.pi);q=.02;TO=math.sqrt(TH**2+12*q/math.pi)
def occ(w,T):return expit(-w/T)
def h(p):return -xlogy(p,p)-xlogy(1-p,1-p)
def integrate(f):return quad(f,0,40*TO,epsabs=1e-12,epsrel=1e-12)[0]/math.pi
rows=[]
for chi in [0,.25,.5,.9,1]:
    n=lambda w:(1-chi)*occ(w,TH)+chi*occ(w,TO)
    b=lambda w:chi*occ(w,TH)+(1-chi)*occ(w,TO)
    qc=integrate(lambda w:w*(n(w)-occ(w,TH)))
    s=integrate(lambda w:h(n(w))-h(occ(w,TH)))
    mutual=integrate(lambda w:h(n(w))+h(b(w))-h(occ(w,TH))-h(occ(w,TO)))
    teff=math.sqrt(TH**2+12*qc/math.pi)
    floor=TH*s+3*s*s/math.pi
    rows.append(dict(chi=chi,q=qc,s=s,thermal_smax=math.pi*(teff-TH)/6,
        floor=floor,strict_excess=qc-floor,mutual_information_rate=mutual))
    assert abs(qc-chi*q)<1e-12 and qc+1e-12>=floor and mutual>=-1e-12
    if 0<chi<1:assert qc-floor>0 and mutual>0
# Fock-space realization: fermionic exchange; not a product reset for references.
a=np.array([[0,1],[0,0]],complex);I=np.eye(2);Z=np.diag([1,-1])
c0=np.kron(a,I);c1=np.kron(Z,a);N0=c0.conj().T@c0;N1=c1.conj().T@c1
many=[]
for w in [.2,.7,2.]:
    g=.05;H=w*(N0+N1)+g*(c0.conj().T@c1+c1.conj().T@c0)
    assert np.linalg.eigvalsh(H).min()>-1e-12
    p0=occ(w,TH);p1=occ(w,TO)
    rho=np.kron(np.diag([1-p0,p0]),np.diag([1-p1,p1]))
    for theta in [.2,.8,math.pi/2]:
        U=expm(-1j*H*theta/g);out=U@rho@U.conj().T
        n0=float(np.trace(out@N0).real);n1=float(np.trace(out@N1).real)
        target=math.cos(theta)**2*p0+math.sin(theta)**2*p1
        covariance=np.array([[np.trace(out@c0.conj().T@c0),np.trace(out@c1.conj().T@c0)],
            [np.trace(out@c0.conj().T@c1),np.trace(out@c1.conj().T@c1)]])
        residual=max(abs(n0-target),abs(n0+n1-p0-p1),abs(np.trace(H@(out-rho))))
        assert residual<1e-12
        many.append(dict(w=w,theta=theta,n0=n0,residual=float(residual),
            energy_transfer=w*(n0-p0),cross_abs=float(abs(covariance[0,1]))))
# Point splitting, using the exact finite-temperature CAR kernel.
def kernel(s,T):return 1j*T/(2*np.sinh(math.pi*T*s))
point=[]
for theta,velocity in [(.3,.2),(.8,.5),(1.4,-.3)]:
    target=math.cos(theta)**2*math.pi*TH**2/12+math.sin(theta)**2*math.pi*TO**2/12+velocity**2/(4*math.pi)
    errors=[]
    for ds in [.004,.002,.001]:
        tm=theta-velocity*ds/2;tp=theta+velocity*ds/2
        C=math.cos(tm)*math.cos(tp)*kernel(ds,TH)+math.sin(tm)*math.sin(tp)*kernel(ds,TO)
        value=float((1j*(C-1j/(2*math.pi*ds))/ds).real)
        errors.append(abs(value-target))
    assert errors[-1]<2e-8 and errors[-1]<errors[0]
    point.append(dict(theta=theta,velocity=velocity,flux=target,point_split_errors=errors))
# Smooth finite switch: both outgoing ports carry half the pump work.
delta=math.pi/3;duration=10.
pump=quad(lambda t:(delta*math.pi/(2*duration)*math.sin(math.pi*t/duration))**2/(2*math.pi),0,duration)[0]
analytic=delta**2*math.pi/(16*duration)
assert abs(pump-analytic)<1e-14
# Stationary NON-KMS covariance still gives the same state-clock equation.
a_clock=.01/(24*math.pi);R0=math.sqrt(4.7975)
clock=[]
for chi in [.25,.5,1.]:
    qc=chi*q;k=.01
    def rhs(eta,y):
        R,d=y;return [R*d,(k*qc-R*d)/a_clock-d*d/2]
    sol=solve_ivp(rhs,[0,90],[R0,k*qc/R0],method='Radau',rtol=1e-10,atol=1e-12,dense_output=True)
    assert sol.success
    yy=sol.sol(np.linspace(0,90,1001));R,d=yy
    assert np.min(d-k*qc/(2*R))>0 and np.max(d-2*k*qc/R)<0
    clock.append(dict(chi=chi,R_end=float(R[-1]),delta_end=float(d[-1]),
        mean_entropy_rate=float(2*math.pi*(R[-1]-R0)/(.01*90))))
qmin=.005;theta_low=math.pi/6;dtheta=math.pi/3;freq=.15
qmax=q+dtheta*dtheta*freq*freq/(16*math.pi);k=.01
def schedule(t):
    th=theta_low+dtheta/2*(1-math.cos(freq*t));dot=dtheta*freq/2*math.sin(freq*t)
    return math.sin(th)**2*q+dot*dot/(4*math.pi)
def changing_rhs(t,y):
    R,d,Q,ds=y;qt=schedule(t)
    return [R*d,(k*qt-R*d)/a_clock-d*d/2,qt,d*d]
changing=solve_ivp(changing_rhs,[0,120],[R0,k*qmin/R0,0,0],method='Radau',
    rtol=1e-10,atol=1e-12,dense_output=True,max_step=.2)
assert changing.success
grid=np.linspace(0,120,2001);RR,dd,QQ,dd2=changing.sol(grid)
assert np.min(dd-k*qmin/(2*RR))>0 and np.max(dd-2*k*qmax/RR)<0
balance=RR[-1]-R0-k*QQ[-1]+a_clock*(dd[-1]-dd[0])+a_clock*dd2[-1]/2
assert abs(balance)<1e-10
variable=dict(qmin=qmin,qmax=qmax,R_end=float(RR[-1]),
    integral_clock_square=float(dd2[-1]),global_integral_bound=8*k*qmax*qmax/(qmin*R0),
    balance_residual=float(balance),actual_q_range=[min(map(schedule,grid)),max(map(schedule,grid))])
cut=10*TO
tail=(TO*(cut+TO)*math.exp(-cut/TO)+TH*(cut+TH)*math.exp(-cut/TH))/math.pi
actual_tail=quad(lambda w:w*(occ(w,TO)-occ(w,TH)),cut,np.inf,epsabs=1e-14)[0]/math.pi
assert actual_tail<=tail
result=dict(TH=TH,TO=TO,q=q,stationary=rows,many_body=many,point_splitting=point,
    switch=dict(delta=delta,duration=duration,pump_total=pump,pump_closed=analytic,
        minimum_total_work=delta**2/(2*math.pi*duration)),clock=clock,
    variable_clock=variable,cutoff=dict(cutoff=cut,tail_bound=tail,actual_tail=actual_tail),
    scope='Root informed self-check, not an independent audit or full apparatus realization.')
(HERE/'CONTACT.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(stationary=rows,switch=result['switch'],tail=result['cutoff']),indent=2))
