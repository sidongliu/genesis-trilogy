"""Root informed derivation checks for an unknown Gaussian input variance."""
from pathlib import Path
import json
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import expm
from scipy.integrate import quad

HERE=Path(__file__).resolve().parent
previous=json.loads((HERE.parent/'research_learned_quantum_access_codex_20261009/checks.json').read_text())
amplitude=previous['compact_pulse']['amplitude']; vacuum_K=.2

def bump(t):
    return np.exp(-1/(1-t*t))

def spectrum(nodes, upper):
    t,wt=leggauss(nodes); w,ww=leggauss(nodes)
    w=(w+1)*upper/2; ww=ww*upper/2
    hat=amplitude*np.cos(w[:,None]*t[None,:]) @ (bump(t)*wt)
    return w, ww*w*hat**2/(4*np.pi)

thermal_variances={}; convergence={}
for nodes,upper in [(600,100),(1000,160)]:
    frequencies, spectral_weights=spectrum(nodes,upper)
    for beta in [.5,1.,2.,4.]:
        value=float(np.sum(spectral_weights/np.tanh(beta*frequencies/2)))
        convergence.setdefault(str(beta),[]).append(value)
        thermal_variances[str(beta)]=value
for values in convergence.values():
    assert abs(values[0]-values[1]) < 1e-8
assert all(thermal_variances[str(x)]>thermal_variances[str(y)]>vacuum_K
           for x,y in [(.5,1.),(1.,2.),(2.,4.)])

# Thermometry is identifiable only inside the declared one-temperature family.
# Verify the derivative and the monotone minimum, not an unrestricted claim
# that one Gaussian variance determines a bath's incoming energy.
def thermal_K(beta):
    return float(np.sum(spectral_weights/np.tanh(beta*frequencies/2)))
def slope_magnitude(beta):
    return float(np.sum(spectral_weights*frequencies/2/np.sinh(beta*frequencies/2)**2))
slopes={str(beta):slope_magnitude(beta) for beta in [.5,1.,2.,4.]}
slope_residual=0.
for beta in [.5,1.,2.,4.]:
    step_beta=1e-5
    numerical=-(thermal_K(beta+step_beta)-thermal_K(beta-step_beta))/(2*step_beta)
    slope_residual=max(slope_residual,abs(numerical-slopes[str(beta)]))
assert slope_residual<1e-8
assert all(slopes[str(x)]>slopes[str(y)]>0 for x,y in [(.5,1.),(1.,2.),(2.,4.)])
nonthermal_occupations=np.array([[1.,0.],[0.,1.]])
nonthermal_variances=.2+2*nonthermal_occupations @ np.array([.1,.1])
nonthermal_energies=nonthermal_occupations @ np.array([1.,4.])
assert nonthermal_variances[0]==nonthermal_variances[1]
assert nonthermal_energies[0]!=nonthermal_energies[1]

# Actual one-oscillator thermal density matrices reproduce the Gaussian
# channel, not just a Gaussian random-noise surrogate.
cutoff=64; b=np.diag(np.sqrt(np.arange(1,cutoff)),1)
Z=np.diag([1.,-1.]); I=np.eye(2)
alpha=1.1; h=.5
mode_residual=0.; reconstruction_residual=0.
for nbar in [.1,.5,1.]:
    ratio=nbar/(1+nbar)
    probabilities=(1-ratio)*ratio**np.arange(cutoff)
    probabilities/=np.sum(probabilities)
    rho_env=np.diag(probabilities)
    code_plus=np.ones((2,2))/2
    actual_K=vacuum_K*(2*nbar+1)
    actual_means=[]
    for command in [0.,h,-h]:
        m=1-alpha*command
        U=expm(-1j*np.sqrt(vacuum_K)*m*np.kron(Z,b+b.T))
        joint=U @ np.kron(code_plus,rho_env) @ U.conj().T
        output=np.trace(joint.reshape(2,cutoff,2,cutoff),axis1=1,axis2=3)
        mean=float(2*output[0,1].real)
        actual_means.append(mean)
        mode_residual=max(mode_residual,abs(mean-math.exp(-2*actual_K*m*m)))
    logs=np.log(actual_means)
    recovered_K=-logs[0]/2
    recovered_alpha=(logs[1]-logs[2])/(8*h*recovered_K)
    reconstruction_residual=max(reconstruction_residual,abs(recovered_K-actual_K),abs(recovered_alpha-alpha))
assert max(mode_residual,reconstruction_residual)<1e-11

# The two-setting shortcut uses the known sign branch. Without it, two
# different gain/covariance pairs can have exactly the same two record means.
shortcut_residual=0.
shortcut_rng=np.random.default_rng(49264)
for _ in range(1000):
    gain=shortcut_rng.uniform(.8,1.2); cov=shortcut_rng.uniform(.2,.8)
    uu=[np.sqrt(cov)*(1-gain*h),np.sqrt(cov)*(1+gain*h)]
    recovered_gain=(uu[1]-uu[0])/(h*(uu[1]+uu[0]))
    recovered_cov=(uu[1]+uu[0])**2/4
    shortcut_residual=max(shortcut_residual,abs(recovered_gain-gain),abs(recovered_cov-cov))
assert shortcut_residual<1e-13
branch_means=[np.exp(-2*cov*np.array([(1-gain)**2,(1+gain)**2]))
              for gain,cov in [(.5,.8),(2.,.2)]]
assert np.max(np.abs(branch_means[0]-branch_means[1]))<1e-15

# Counterexample to using the vacuum two-setting contrast unchanged:
# alpha times K/vacuum_K would be returned, rather than alpha.
old_inferred=[alpha*(2*nbar+1) for nbar in [.1,.5,1.]]

# Independent outcome draws and a declared positive covariance interval.
rng=np.random.default_rng(49263)
amin,amax=.8,1.2; Kmin,Kmax=.2,.8; zeta=.01; step=1/4096
rmin=math.exp(-2*Kmax*(1+amax*h)**2)
N_certificate=10**9
eta=math.sqrt(2*math.log(6/zeta)/N_certificate)
assert eta<=rmin/2
delta=eta/(Kmin*rmin)*(1/(2*h)+amax)
bound_m=delta/amin+amax*step/2
certificate_error=-math.expm1(-200*Kmax*bound_m**2)/2
assert certificate_error<.5
pilots=[]; histories=20000; M=100; N=4096
for actual_K in [thermal_variances['4.0'],thermal_variances['1.0'],thermal_variances['0.5']]:
    assert Kmin<=actual_K<=Kmax
    means=np.exp(-2*actual_K*np.array([1.,(1-alpha*h)**2,(1+alpha*h)**2]))
    counts=rng.binomial(N,(1+means)/2,size=(histories,3))
    logs=np.log(np.clip(2*counts/N-1,rmin/2,1))
    estimated_K=np.clip(-logs[:,0]/2,Kmin,Kmax)
    estimated_alpha=np.clip((logs[:,1]-logs[:,2])/(8*h*estimated_K),amin,amax)
    a=np.round((1/estimated_alpha)/step)*step
    m=1-alpha*a
    loss=-np.expm1(-2*M*actual_K*m*m)/2
    pilots.append(dict(K=actual_K,N_per_setting=N,histories=histories,
        estimated_alpha_mean=float(np.mean(estimated_alpha)),
        mean_squared_mismatch=float(np.mean(m*m)),
        mean_error_100=float(np.mean(loss)),
        mean_error_se=float(np.std(loss,ddof=1)/np.sqrt(histories)),
        frozen_error=-math.expm1(-2*M*actual_K*.1**2)/2))

# Verify the finite-record shortcut's deterministic derivative bound in its
# true mean intervals, rather than drawing independent inputs for the bound.
shortcut_certificate_residual=0.
eta2=math.sqrt(2*math.log(4/zeta)/N_certificate)
umin=np.sqrt(Kmin)*(1-amax*h); rmax=math.exp(-2*umin*umin)
delta2=eta2/(2*h*rmin*umin*umin)
for _ in range(10000):
    gain=shortcut_rng.uniform(amin,amax); cov=shortcut_rng.uniform(Kmin,Kmax)
    true_means=np.exp(-2*cov*np.array([(1-gain*h)**2,(1+gain*h)**2]))
    deviations=shortcut_rng.uniform(-eta2,eta2,size=2)
    sample_means=np.clip(true_means+deviations,rmin/2,rmax)
    x,y=np.sqrt(-np.log(sample_means)/2)
    inferred=np.clip((y-x)/(h*(y+x)),amin,amax)
    assert abs(inferred-gain)<=delta2
    shortcut_certificate_residual=max(shortcut_certificate_residual,abs(inferred-gain))

# Finite heat/stress background in the stated u clock, not rapidity eta:
# each beta uses the chiral Bose integral 2 int omega n /(4pi).
background_residual=0.; backgrounds={}
for beta in [.5,1.,2.,4.]:
    value=quad(lambda w: w/np.expm1(beta*w)/(2*np.pi),0,100/beta,epsabs=1e-11)[0]
    expected=np.pi/(12*beta**2)
    background_residual=max(background_residual,abs(value-expected))
    backgrounds[str(beta)]=value
assert background_residual<1e-12

results=dict(thermal_compact_variances=thermal_variances,quadrature_convergence=convergence,
    thermal_covariance_slope=slopes,thermal_slope_finite_difference_residual=slope_residual,
    general_Gaussian_counterexample=dict(variances=nonthermal_variances.tolist(),energies=nonthermal_energies.tolist()),
    thermal_mode_channel_residual=mode_residual,unknown_gain_variance_reconstruction_residual=reconstruction_residual,
    incorrect_vacuum_formula_inferred_gains=old_inferred,
    two_setting_shortcut_residual=shortcut_residual,
    two_setting_ambiguous_branch_means=[x.tolist() for x in branch_means],
    two_setting_certificate=dict(max_checked_gain_error=shortcut_certificate_residual,
        conservative_error_bound=delta2,assumptions='h alpha_max < 1; clipped positive means; same covariance'),
    certificate=dict(K_interval=[Kmin,Kmax],N_per_setting=N_certificate,
        total_queries=3*N_certificate,rmin=rmin,eta=eta,alpha_error_bound=delta,
        command_grid=step,mismatch_bound=bound_m,error_100_bound=certificate_error,
        scope='Conservative uniform bound; not a practical or optimal budget claim.'),
    pilots=pilots,u_clock_KMS_backgrounds=backgrounds,background_integral_residual=background_residual,
    scope='Centered Gaussian stationary calibration, fresh independent ports. Incoming thermal background is real stress; not a free rapidity reference or a complete thermal apparatus.')
(HERE/'checks.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
