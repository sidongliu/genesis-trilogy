"""Deterministic covariance and self-consistent mean-source boundary checks.

Two covariance calculations: thermal Fourier integral on the stationary curve;
real-space H^(1/2) quadratic form on the actual driven null-clock map.
Numerical convergence is evidence, not an interval-arithmetic certificate.
"""
from pathlib import Path
import json
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp, quad
from scipy.special import spherical_jn

HERE=Path(__file__).resolve().parent
PB=3.; L=1.; DUR=8.

def switch(t,amp=1.):
    x=2*np.asarray(t)/DUR-1
    return amp*np.maximum(1-x*x,0.)**3

def derivative(t,amp=1.):
    x=2*np.asarray(t)/DUR-1
    return -12*amp*x*np.maximum(1-x*x,0.)**2/DUR

def zhat(w,amp=1.):
    # integral_{-1}^1 (1-x^2)^3 exp(i z x) dx = 96 j_3(z)/z^3.
    z=w*DUR/2
    value=32/35 if abs(z)<1e-5 else 96*spherical_jn(3,z)/z**3
    return amp*(DUR/2)*value

def thermal_k(c,amp=1.):
    lam=np.sqrt(c)/(L*np.sqrt(PB**2-c))
    def integrand(w):
        weight=lam/np.pi if w==0 else w/np.tanh(np.pi*w/lam)
        return weight*zhat(w,amp)**2/(4*np.pi)
    k,err=quad(integrand,0,200,epsabs=2e-12,epsrel=2e-12,limit=700)
    return k,err,lam

def initial(r):
    # Literal existing compact-source moments, not a new free background fit.
    return np.array([4.,1+.05*r*.75,-.05*r*.25,.05*r*2.257177876,0.,0.])

def evolve(y0,kappa,amp):
    def rhs(t,y):
        u,a,b,ga,energy,isq=y
        c=a*a+b*ga; rb=np.sqrt(PB**2-c)
        speed=(b*u*u+2*a*u-ga)/(2*L*rb)
        dz=derivative(t,amp); f=dz*dz/(4*speed*speed)
        return [speed,kappa*u*f*speed,-kappa*f*speed,
                kappa*u*u*f*speed,f*speed,dz*dz]
    return solve_ivp(rhs,[0,DUR],y0,rtol=2e-12,atol=2e-13,dense_output=True,max_step=.025)

def fractional_k(sol,amp,n):
    x,w=leggauss(n); t=(x+1)*DUR/2; w=w*DUR/2
    y=sol.sol(t); u,a,b,ga=y[:4]
    rb=np.sqrt(PB**2-a*a-b*ga)
    speed=(b*u*u+2*a*u-ga)/(2*L*rb)
    z=switch(t,amp); dz=derivative(t,amp)
    du=u[:,None]-u[None,:]; diff=z[:,None]-z[None,:]
    np.fill_diagonal(du,1.)
    kernel=(diff/du)**2
    np.fill_diagonal(kernel,(dz/speed)**2)
    wu=w*speed
    inside=np.sum(wu[:,None]*wu[None,:]*kernel)
    lo=sol.y[0,0]; hi=sol.y[0,-1]
    outside=2*np.sum(wu*z*z*(1/(u-lo)+1/(hi-u)))
    return float((inside+outside)/(8*np.pi))

def returned_source(end,population,kappa):
    """A recorded bit selects P; only the ensemble source uses its probability.

    The controller receives no probability or C. The same proper clock schedules
    a second, distinct compact contact, 9 <= tau <= 11, amplitude 1/4.
    """
    def dz(t):
        x=t-10
        return -1.5*x*max(1-x*x,0.)**2
    def rhs(t,y):
        u,a,b,ga,energy,isq=y
        rb=np.sqrt(PB**2-a*a-b*ga)
        speed=(b*u*u+2*a*u-ga)/(2*L*rb)
        d=dz(t); f=population*d*d/(4*speed*speed)
        return [speed,kappa*u*f*speed,-kappa*f*speed,
                kappa*u*u*f*speed,f*speed,population*d*d]
    sol=solve_ivp(rhs,[8,11],end,rtol=2e-12,atol=2e-13,
        dense_output=True,max_step=.02)
    assert sol.success
    before_c=end[1]**2+end[2]*end[3]
    final=sol.y[:,-1]; u,a,b,ga,energy,isq=final
    c=a*a+b*ga; rb0=np.sqrt(PB**2-before_c)
    exact=PB**2-(rb0-kappa*L*(isq-end[5])/4)**2
    assert abs(c-exact)<3e-10
    yy=sol.sol(np.linspace(8,11,2001)); uu,aa,bb,gg=yy[:4]
    dd=(aa+PB)*uu-gg; vv=(aa+bb*uu-PB)/dd
    assert np.min(1+uu*vv)>0 and np.min(PB**2-aa*aa-bb*gg)>0
    return dict(next_switch_clock_window=[9,11],next_switch_amplitude=.25,
        next_population=population,u_next_start=float(sol.sol(9)[0]),
        u_end=float(u),c_end=float(c),invariant_balance_residual=float(abs(c-exact)),
        next_clock_source_energy=float((isq-end[5])/4),
        next_null_source_energy=float(energy-end[4]),
        detector_and_next_null_energy=float(energy),
        same_current=True,reset=False,program_receives_only_record_bit=True,
        min_one_plus_uv=float(np.min(1+uu*vv)))

def run():
    out={"clock_duration":DUR,"boundary_dilaton":PB,
         "model":"Transparent current boundary-source completion; classical mean JT geometry.",
         "not_claimed":"Full local apparatus/support/clock stress, outcome-conditioned quantum gravity, thermal recycle, independent review.",
         "stationary":[],"driven":[],"wide_pair":[]}
    cs=[float(initial(r)[1]**2+initial(r)[2]*initial(r)[3]) for r in [.5,.9]]
    unit=[thermal_k(c)[0] for c in cs]
    optimum=float(np.sqrt(np.log(unit[1]/unit[0])/(2*(unit[1]-unit[0]))))
    amp=4/3  # finite rational switch parameter, close to the stationary optimum
    out['stationary_contrast_optimal_amplitude']=optimum
    out['amplitude']=amp
    for r,c in zip([.5,.9],cs):
        sol=evolve(initial(r),0.,amp)
        fk=thermal_k(c,amp)
        real=[dict(nodes=n,k=fractional_k(sol,amp,n)) for n in [160,320,640]]
        assert abs(real[-1]['k']-fk[0])<3e-10
        out['stationary'].append(dict(r=r,c=c,temperature=fk[2]/(2*np.pi),
            fourier_k=fk[0],quad_error=fk[1],real_space=real,
            flip_probability=float(-np.expm1(-2*fk[0])/2)))
        for kappa in [.001,.01,.05]:
            sol=evolve(initial(r),kappa,amp)
            assert sol.success
            end=sol.y[:,-1]; u,a,b,ga,energy,isq=end
            cend=a*a+b*ga
            rb0=np.sqrt(PB**2-c); rbend=np.sqrt(PB**2-cend)
            exact_c=PB**2-(rb0-kappa*L*isq/4)**2
            c_res=abs(cend-exact_c)
            assert c_res<3e-10
            ys=sol.sol(np.linspace(0,DUR,2001)); uu,aa,bb,gg=ys[:4]
            cc=aa*aa+bb*gg; dd=(aa+PB)*uu-gg
            vv=(aa+bb*uu-PB)/dd
            d=1+uu*vv
            p=bb*uu*uu+2*aa*uu-gg
            assert np.min(d)>0 and np.min(p)>0 and np.min(PB**2-cc)>0
            real=[dict(nodes=n,k=fractional_k(sol,amp,n)) for n in [160,320,640]]
            assert abs(real[-1]['k']-real[-2]['k'])<2e-9
            k=real[-1]['k']; prob=float(-np.expm1(-2*k)/2)
            out['driven'].append(dict(r=r,kappa=kappa,k=k,flip_probability=prob,
                real_space=real,u_end=u,c_end=cend,invariant_balance_residual=c_res,
                clock_source_energy=isq/4,null_source_energy=energy,
                clock_energy_balance_residual=abs((rb0-rbend)/(kappa*L)-isq/4),
                min_one_plus_uv=float(d.min()),min_P=float(p.min()),
                min_boundary_gap=float((PB**2-cc).min())))
            if kappa==.05:
                out['driven'][-1]['physical_return']=returned_source(end,.9-.4*prob,kappa)
    probs=[row['flip_probability'] for row in out['stationary']]
    out['stationary_record_tv']=abs(probs[1]-probs[0])
    out['stationary_equal_prior_binary_error']=(1-out['stationary_record_tv'])/2
    out['next_angle_mean_separation']=(np.pi/2)*out['stationary_record_tv']
    out['driven_record_separations']=[dict(kappa=k,
        tv=abs(out['driven'][3+i]['flip_probability']-out['driven'][i]['flip_probability']))
        for i,k in enumerate([.001,.01,.05])]
    physical=[row for row in out['driven'] if row['kappa']==.05]
    out['physical_same_gravity']=[dict(r=row['r'],
        detector_flip_probability=row['flip_probability'],
        next_projection_population=.9-.4*row['flip_probability']) for row in physical]
    out['physical_next_source_coefficient_difference']=.4*abs(
        physical[1]['flip_probability']-physical[0]['flip_probability'])
    out['exact_clock_source_energy']=float(512*amp**2/(385*DUR))
    assert abs(out['exact_clock_source_energy']-physical[0]['clock_source_energy'])<1e-10
    out['fixed_boundary_charge_budget']=[dict(r=row['r'],
        available_clock_source_charge=float(np.sqrt(PB**2-row['c'])/.05),
        contact_count_strict_upper=float(np.sqrt(PB**2-row['c'])/(.05*out['exact_clock_source_energy'])),
        necessary_max_contacts=190,scope='Necessary positive-source budget, not a multiple-contact construction.')
        for row in out['stationary']]
    # Wider invariant pair, only to display finite-record resolving power;
    # do not substitute it for the inherited source-selected two branches.
    for c in [1.,4.]:
        k,err,lam=thermal_k(c,1.)
        out['wide_pair'].append(dict(c=c,k=k,probability=float(-np.expm1(-2*k)/2)))
    (HERE/'RESULTS.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':run()
