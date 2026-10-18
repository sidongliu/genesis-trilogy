import json
import numpy as np
rng = np.random.default_rng(20261012)
lam, b, B, U, dt, readvar = .7, 1.3, .8, .6, .5, .01
f = lambda t,l: -np.expm1(-l*t)/l
k1, k2 = b*B*f(dt,lam), b*B*f(2*dt,lam)
q = k2/k1-1
assert abs(-np.log(q)/dt-lam)<1e-14
# Conditional response cancels any old state with fresh signs.
resids=[]
for old in (-4.,0.,2.,7.):
    for t in (dt,2*dt):
        alpha=B*f(t,lam)
        ys=[b*(np.exp(-lam*t)*old+alpha*u) for u in (-U,U)]
        moment=sum(u*y/U**2 for u,y in zip((-U,U),ys))/2
        resids.append(abs(moment-b*alpha))
assert max(resids)<1e-14
# Literal continuing carrier: no independent preparations or equilibrium restart.
n, replicas = 20000, 64
x=np.full(replicas,2.)
sums=np.zeros((2,replicas))
moment_variances=np.zeros(2)
x2=4.
for i in range(2*n):
    j=i%2
    t=(j+1)*dt
    decay=np.exp(-lam*t)
    innovation=(1-decay**2)/lam
    u=U*rng.choice([-1,1],size=replicas)
    x=decay*x+B*f(t,lam)*u+np.sqrt(innovation)*rng.normal(size=replicas)
    z=b*x+np.sqrt(readvar)*rng.normal(size=replicas)
    sums[j]+=u*z/U**2
    moment_variances[j]+=(b*b*decay**2*x2+b*b*innovation+readvar)/(U*U)
    x2=decay**2*x2+(B*U*f(t,lam))**2+innovation
est=sums/n
variance_exact=moment_variances/n**2
mean_est=est.mean(axis=1)
standard_mean=np.sqrt(variance_exact/replicas)
assert np.all(np.abs(mean_est-[k1,k2])<5*standard_mean)
# Uniform moment/parameter bounds tested on every corner of their error square.
lm, lp, bm, bp, v0 = .5,.9,1.,1.6,4.
vs=max(v0,1/lm+(B*U/lm)**2)
Q=(bp*bp*vs+bp*bp/lm+readvar)/U**2
km=bm*B*f(dt,lp)
eta=.002
elam=3*eta/((km-eta)*dt*np.exp(-lp*dt))
eb=eta/(B*f(dt,lp))+bp*dt**2/(2*f(dt,lp))*elam
corners=[]
for delta1 in (-eta,eta):
    for delta2 in (-eta,eta):
        kh1,kh2=k1+delta1,k2+delta2
        qh=np.clip(kh2/kh1-1,np.exp(-lp*dt),np.exp(-lm*dt))
        lh=-np.log(qh)/dt
        bh=np.clip(kh1/(B*f(dt,lh)),bm,bp)
        assert abs(lh-lam)<=elam and abs(bh-b)<=eb
        target=.05
        decaytarget=.6
        Umax=.6
        th=-np.log(decaytarget)/lh
        uh=target*lh/(bh*B*(1-decaytarget))
        assert uh<=Umax
        actual=b*B*f(th,lam)*uh
        taumax=-np.log(decaytarget)/lm
        errbound=Umax*B*(taumax*eb+bp*taumax**2*elam/2)
        assert abs(actual-target)<=errbound
        corners.append({'lambda_hat':float(lh),'gain_hat':float(bh),
                        'next_duration':float(th),'next_force':float(uh),
                        'actual_readout_displacement':float(actual),
                        'displacement_bound':float(errbound)})
# A past-aligned coin is not a calibration reference.
old=2.
aligned_moment=b*(np.exp(-lam*dt)*old+B*f(dt,lam)*U)/U
assert abs(aligned_moment-k1)>1
print(json.dumps({'passed':True,'population_response_moments':[k1,k2],
 'conditional_old_state_cancellation_residual':max(resids),
 'same_carrier_replicas':replicas,'intervals_per_duration':n,
 'empirical_mean_moments':mean_est.tolist(),
 'exact_martingale_variance_of_means':variance_exact.tolist(),
 'uniform_variance_constant':Q,'lambda_error_bound':elam,'gain_error_bound':eb,
 'corner_next_actions':corners,'aligned_coin_bias':aligned_moment-k1},indent=2))

