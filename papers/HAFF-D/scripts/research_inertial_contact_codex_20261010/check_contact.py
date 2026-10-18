"""Current algebra coefficients and positive harmonic regulator; no paper writes.

The harmonic regulator checks the quadratic Hamiltonian, not a finite-mode
approximation certificate for a nonequilibrium fermion scattering channel.
Outputs are local artifacts. Do not run in this directory after freezing.
"""
from pathlib import Path
import json, math
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh
from scipy.special import expit

HERE=Path(__file__).resolve().parent
GAMMA=1/(2*math.pi)

def force_spectrum(w,t1,t2,a):
    # Full filled Dirac sea; both summands decay at both integration ends.
    lim=50*max(t1,t2)+abs(w)+2
    def integrand(e):
        n1=expit(-e/t1);n2=expit(-e/t2)
        return n1*expit((e+w)/t2)+n2*expit((e+w)/t1)
    return quad(integrand,-lim,lim,epsabs=2e-12,epsrel=2e-12,limit=300)[0]*math.exp(-a*a*w*w)/(2*math.pi)

def spectral_checks():
    a=.2;rows=[]
    for t1,t2 in [(.2,.2),(.2,.7),(.7,1.3)]:
        for w in [0,.03,.4,1.7]:
            sp=force_spectrum(w,t1,t2,a);sm=force_spectrum(-w,t1,t2,a)
            anti=w/math.pi*math.exp(-a*a*w*w)
            exact=2*t1/math.pi/2 if w==0 else w/(math.pi*(-math.expm1(-w/t1)))*math.exp(-a*a*w*w)
            rows.append(dict(T1=t1,T2=t2,omega=w,Splus=sp,Sminus=sm,commutator_residual=sp-sm-anti,
                equal_temperature_residual=sp-exact if t1==t2 else None))
    kernel=lambda s:GAMMA/(math.sqrt(math.pi)*a)*math.exp(-s*s/(4*a*a))
    mass=quad(kernel,0,np.inf,epsabs=1e-13)[0]
    fourier=[]
    for w in [0,.5,2,5]:
        got=quad(lambda s:kernel(s)*math.cos(w*s),0,4,epsabs=1e-13)[0]
        fourier.append(dict(omega=w,real_kernel=got,formula=GAMMA*math.exp(-a*a*w*w)))
    assert abs(mass-GAMMA)<1e-12
    assert max(abs(r['commutator_residual']) for r in rows)<1e-11
    assert max(abs(r['equal_temperature_residual']) for r in rows if r['equal_temperature_residual'] is not None)<1e-11
    return dict(gamma=GAMMA,kernel_integral=mass,noise=rows,kernel_fourier=fourier)

def regulator(n=192,a=.2,upper=14):
    I,J,k,K=10.,20.,1.,.1
    dw=upper/n;om=(np.arange(n)+.5)*dw
    cc=om*np.sqrt(2*GAMMA/math.pi*np.exp(-a*a*om*om)*dw)
    mass=np.r_[I,J,np.ones(n)];stiff=np.zeros((n+2,n+2))
    stiff[0,0]=k+np.sum(cc*cc/(om*om));stiff[0,1]=stiff[1,0]=-k
    stiff[1,1]=k+K;stiff[2:,2:]=np.diag(om*om)
    stiff[0,2:]=stiff[2:,0]=-cc
    dinv=1/np.sqrt(mass)
    lam,O=eigh(dinv[:,None]*stiff*dinv[None,:]);freq=np.sqrt(lam)
    assert min(lam)>0
    return mass,stiff,om,cc,freq,O

def mean_solution(A,times,reg):
    mass,stiff,om,cc,freq,O=reg
    x0=np.zeros(len(mass));x0[1]=A;z0=O.T@(np.sqrt(mass)*x0)
    z=np.cos(times[:,None]*freq)*z0
    zd=-np.sin(times[:,None]*freq)*z0*freq
    x=(z@O.T)/np.sqrt(mass);v=(zd@O.T)/np.sqrt(mass)
    theta,y=x[:,0],x[:,1];vt,vy=v[:,0],v[:,1]
    em=.5*mass[0]*vt*vt+.5*mass[1]*vy*vy+.5*(theta-y)**2+.05*y*y
    shifted=x[:,2:]-theta[:,None]*cc/(om*om)
    eb=.5*np.sum(v[:,2:]**2+om*om*shifted**2,axis=1)
    et=em+eb
    # Independent canonical equations checked on the spectral trajectory.
    dzdd=-z*freq*freq
    acc=(dzdd@O.T)/np.sqrt(mass)
    force_res=np.max(np.abs(mass*acc+x@stiff.T))
    torque=np.sum(cc*shifted,axis=1)
    mech_dot=vt*(mass[0]*acc[:,0]+theta-y)+vy*(mass[1]*acc[:,1]+y-theta+.1*y)
    bath_dot=np.sum(v[:,2:]*acc[:,2:]+om*om*shifted*(v[:,2:]-vt[:,None]*cc/(om*om)),axis=1)
    ward=np.max(abs(mech_dot+bath_dot))
    return dict(A=A,initial_displacement_energy=.55*A*A,
        max_total_energy_residual=float(np.max(abs(et-et[0]))),canonical_force_residual=float(force_res),ward_residual=float(ward),
        torque_identity_residual=float(np.max(abs(mech_dot-vt*torque))),energy_rows_are_displacement_energy=True,
        rows=[dict(time=float(times[j]),theta=float(theta[j]),y=float(y[j]),mechanical_energy=float(em[j]),
            shifted_bath_energy=float(eb[j]),theta_velocity=float(vt[j]),chi_mean_path=float(math.sin(theta[j])**2)) for j in [0,20,80,200,400,800]],
        max_abs_theta=float(np.max(abs(theta))),final_bath_energy=float(eb[-1]))

def equilibrium_check(reg,T=.7,t=17.):
    mass,stiff,om,cc,freq,O=reg
    # Full interacting Gibbs state, not a product reset. V means symmetrized covariance.
    d=1/np.tanh(freq/(2*T))
    Vq=(O*(d/(2*freq)))@O.T
    Vp=(O*(d*freq/2))@O.T
    C=np.diag(np.cos(freq*t));S=np.diag(np.sin(freq*t))
    diag_q=np.diag(d/(2*freq));diag_p=np.diag(d*freq/2)
    newq=C@diag_q@C+(S/freq[:,None])@diag_p@(S/freq[:,None]).T
    newp=(-S*freq[:,None])@diag_q@(-S*freq[:,None]).T+C@diag_p@C
    covres=max(np.max(abs(newq-diag_q)),np.max(abs(newp-diag_p)))
    velocity_variance=Vp[0,0]/mass[0]
    # Finite regulator stationarity with nonzero velocity is a strict boundary
    # against importing only the positive c-number pump term.
    assert covres<1e-11 and velocity_variance>0
    theta_variance=Vq[0,0]/mass[0]
    return dict(T=T,covariance_stationarity_residual=float(covres),theta_velocity_variance=float(velocity_variance),theta_variance=float(theta_variance),
        isolated_positive_pump_term=float(GAMMA*velocity_variance),net_equilibrium_energy_change=0.,
        full_gibbs_correlations_retained=True)

def record_observable(reg,T=.02,t=8.):
    # These are genuine quantum coordinate observables, NOT source-flux data.
    mass,stiff,om,cc,freq,O=reg
    qcov=(O*((1/np.tanh(freq/(2*T)))/(2*freq)))@O.T
    var=qcov[0,0]/mass[0];rows=[]
    for A in [.5,1.3]:
        x0=np.zeros(len(mass));x0[1]=A
        theta=(O@(np.cos(freq*t)*(O.T@(np.sqrt(mass)*x0))))[0]/math.sqrt(mass[0])
        chi=(1-math.exp(-2*var)*math.cos(2*theta))/2
        rows.append(dict(record_battery_displacement=A,theta_mean=float(theta),theta_variance=float(var),
            expectation_sin_theta_squared=float(chi),displacement_cost=.55*A*A))
    return dict(T=T,time=t,rows=rows,observable_difference=abs(rows[0]['expectation_sin_theta_squared']-rows[1]['expectation_sin_theta_squared']),
        not_an_output_transmission_certificate=True,initial_common_state='displaced full interacting Gibbs, with all correlations')

def memory_check(reg):
    mass,stiff,om,cc,freq,O=reg
    a=.2;rows=[]
    for t in [0,.1,.3,1,5,20,80]:
        got=np.sum(cc*cc/(om*om)*np.cos(om*t))
        expected=GAMMA/(math.sqrt(math.pi)*a)*math.exp(-t*t/(4*a*a))
        rows.append(dict(time=t,discrete_kernel=float(got),continuum_kernel=float(expected),difference=float(got-expected)))
    first=quad(lambda s:s*GAMMA/(math.sqrt(math.pi)*a)*math.exp(-s*s/(4*a*a)),0,np.inf)[0]
    return dict(rows=rows,first_moment=first,formula=2*GAMMA*a/math.sqrt(math.pi),
        continuum_error_not_certified_by_sampled_times=True)

def independent_ode(A,reg,t=25.):
    mass,K,om,cc,freq,O=reg;n=len(mass)
    x0=np.zeros(n);x0[1]=A;init=np.r_[x0,np.zeros(n)]
    def rhs(t,state):return np.r_[state[n:],-(K@state[:n])/mass]
    sol=solve_ivp(rhs,[0,t],init,method='DOP853',rtol=3e-10,atol=2e-11,t_eval=[t])
    z0=O.T@(np.sqrt(mass)*x0)
    exact=np.r_[O@(np.cos(freq*t)*z0)/np.sqrt(mass),O@(-np.sin(freq*t)*freq*z0)/np.sqrt(mass)]
    return dict(time=t,residual=float(np.max(abs(exact-sol.y[:,-1]))),calls=sol.nfev)

if __name__=='__main__':
    assert not (HERE/'FREEZE.sha256').exists()
    reg=regulator();times=np.linspace(0,80,801)
    results=dict(spectrum=spectral_checks(),regulator=dict(modes=len(reg[2]),width=.2,upper_frequency=14,
        positive_smallest_frequency=float(min(reg[4])),finite_bath_not_continuum_certificate=True),
        branches=[mean_solution(A,times,reg) for A in [.5,1.3]],equilibrium=equilibrium_check(reg),
        ode=independent_ode(1.3,reg),record_observable=record_observable(reg),memory=memory_check(reg))
    assert results['ode']['residual']<1e-7
    assert all(r['max_total_energy_residual']<1e-11 for r in results['branches'])
    (HERE/'CONTACT.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
